import os
import time
import pandas as pd
from google import genai
from google.genai import types
from tqdm import tqdm
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ==============================================================================
# CONFIGURATION
# ==============================================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL   = "gemini-2.5-flash"

INPUT_XLSX = "reviews.xlsx"
SHEETS = [
    "local_player_reviews_blr_maps",
    "tech_player_reviews_play_store",
]

BATCH_SIZE    = 20   # number of reviews sent to the API in a single call
MAX_RETRIES   = 1    # retries per batch before giving up and filling with None
RETRY_DELAY   = 1    # seconds to wait between retries (multiplied by attempt number)

# ==============================================================================
# COMPLAINT CATEGORIES
# Each category maps to a bit position (0–9) in the model's output string.
# ==============================================================================
CATEGORIES = """\
0. Asset Damage: Physical harm, scratches, or breakage of items due to rough handling or poor transit.
1. Theft & Loss: Belongings stolen by workers or failing to arrive at the destination entirely.
2. Service Non-Fulfillment: Complete failure to show up or canceling the job after a booking was confirmed.
3. Timing & Delays: Team arrives significantly later than promised or unilaterally changes the moving slot without asking.
4. Financial Extortion: Demanding more money than the quote, forcing tips, or refusing to unload until extra cash is paid.
5. Customer Support Failure: Company support team is unreachable, unhelpful, or ignores complaints.
6. On ground staff Incompetence: On-ground workers lack the tools, skills, or knowledge to perform the job properly.
7. Packing Material Quality: Failure to use promised materials or using thin, substandard, flimsy protection.
8. Vendor and Labor Behaviour: On-site workers or vendor are rude, disrespectful, verbally abusive, or behave unprofessionally.
9. Inadequate Logistics and Resources: Sending a truck too small or failing to provide enough laborers for the volume of goods."""

CATEGORY_KEYS = [
    "Asset Damage",
    "Theft & Loss",
    "Service Non-Fulfillment",
    "Timing & Delays",
    "Financial Extortion",
    "Customer Support Failure",
    "On ground staff Incompetence",
    "Packing Material Quality",
    "Vendor and Labor Behaviour",
    "Inadequate Logistics and Resources",
]

N_CATS = len(CATEGORY_KEYS)


# ==============================================================================
# PROMPT BUILDER
# Takes a batch of (review_number, review_text) tuples and returns the full prompt.
# ==============================================================================
def build_prompt(batch: list[tuple]) -> str:
    review_lines = "\n".join(f"{num}: {text}" for num, text in batch)

    return f"""You are a complaint classification engine. You do not summarize, explain, or comment. You only output binary classifications.

## TASK
You will be given a list of customer reviews for an Indian packers and movers platform (like Porter or NoBroker).
For each review, classify it against exactly 10 complaint categories.
Each category is either 1 (complaint is present) or 0 (complaint is absent or unclear).

## CATEGORIES & BIT POSITIONS
{CATEGORIES}

## CLASSIFICATION RULES — follow these exactly, no exceptions

### Rule 1: Explicit only
Mark 1 ONLY if the complaint is directly and clearly stated by the reviewer.
Never mark 1 based on inference, assumption, or reading between the lines.
If you are even slightly uncertain → 0.

### Rule 2: Vague complaints are always 0
Phrases like "bad experience", "worst service", "not recommended", "very disappointing" alone → all 0.
There must be a specific, concrete description of what went wrong.

### Rule 3: Positive reviews are always 0
If the review is positive or neutral overall → all 0, even if one minor issue is hinted at.

### Rule 4: Each category is independent
Evaluate every category separately for every review.
Do not let the presence of one complaint influence whether another is marked.
A review can have anywhere from 0 to 10 ones.

### Rule 5: Each review is independent
Do not let earlier reviews in the batch influence how you classify later ones.
Treat every review as if it were the only review you are reading.

## CATEGORY BOUNDARIES — where to draw the line

**Asset Damage vs Theft & Loss**
- Item arrived broken, scratched, or damaged → Asset Damage (1 at position 0)
- Item never arrived, went missing, or was stolen → Theft & Loss (1 at position 1)
- Both can be 1 if review mentions both

**Service Non-Fulfillment vs Timing & Delays**
- Team was confirmed but never showed up for the slot at all, or abandoned job midway → Service Non-Fulfillment (position 2)
- Team did eventually come but was significantly late → Timing & Delays (position 3)
- If team came the next day → Timing & Delays, not Non-Fulfillment
- Never both for the same event

**Financial Extortion vs not a complaint**
- Extra money demanded AFTER the original quote was agreed and accepted → Financial Extortion (position 4)
- Reviewer says initial quoted price was too high or expensive → NOT Financial Extortion → 0
- Tips demanded or forced by workers → Financial Extortion → 1
- Goods held hostage until extra payment → Financial Extortion → 1

**Customer Support Failure vs Vendor and Labor Behaviour**
- Porter/NoBroker's own helpline or app support team was unreachable, slow, or unhelpful → Customer Support Failure (position 5)
- The on-ground vendor, packer, driver, or labour was rude or unprofessional → Vendor and Labor Behaviour (position 8)
- A rude call that connected to on-ground staff → Vendor and Labor Behaviour, NOT Customer Support Failure
- Calls to company helpline that were never answered → Customer Support Failure, NOT Vendor and Labor Behaviour

**On ground staff Incompetence vs Vendor and Labor Behaviour**
- Workers did the job badly due to lack of skill, care, or knowledge → On ground staff Incompetence (position 6)
- Workers were rude, aggressive, disrespectful, or threatening → Vendor and Labor Behaviour (position 8)
- "Unpleasant behaviour", "unprofessional", "rude" alone with no specific description → 0
- Must describe a specific act: shouted, threatened, refused to work, used abusive language, etc.
- Both can be 1 if the same worker was both unskilled AND rude

**On ground staff Incompetence vs Packing Material Quality**
- Worker packed carelessly, ignored instructions, or did not know how to pack → On ground staff Incompetence (position 6)
- Materials themselves were wrong, thin, missing, or substandard → Packing Material Quality (position 7)
- Both can be 1 if review mentions both bad technique and bad materials

**Inadequate Logistics and Resources**
- Wrong vehicle size, too few workers sent, missing equipment, no warehouse → position 9
- This is about planning failures BEFORE the job, not behaviour DURING the job

## BIT POSITION REFERENCE
Position : 0            1            2                      3               4                    5                        6                           7                       8                          9
Category : Asset Damage, Theft & Loss, Service Non-Fulfillment, Timing & Delays, Financial Extortion, Customer Support Failure, On ground staff Incompetence, Packing Material Quality, Vendor and Labor Behaviour, Inadequate Logistics and Resources

## REVIEWS TO CLASSIFY
{review_lines}

## OUTPUT FORMAT
- One line per review, in the same order as input
- Format: <review_number>: <10-character string of 0s and 1s>
- No explanation, no preamble, no markdown, no blank lines between results
- If a review is positive or vague → output all zeros: <number>: 0000000000

Example:
12: 1000000010
47: 0000000000
93: 0001100001"""


# ==============================================================================
# API CALL
# Sends the prompt to Gemini and returns the raw text response.
# ==============================================================================
def call_gemini(prompt: str, client) -> str:
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0),
    )
    return response.text


# ==============================================================================
# RESPONSE PARSER
# Converts the model's raw text output into a list of classification dicts.
# Raises ValueError if any review is missing or the bit string is malformed.
# ==============================================================================
def parse_response(raw_text: str, batch: list[tuple]) -> list[dict]:
    valid_numbers = {num for num, _ in batch}
    results = {}

    for line in raw_text.strip().splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue

        num_part, bits_part = line.split(":", 1)
        bits_part = bits_part.strip()

        try:
            review_num = int(num_part.strip())
        except ValueError:
            continue

        if review_num not in valid_numbers:
            raise ValueError(f"Unexpected review number in response: {review_num}")

        if len(bits_part) != N_CATS or not all(c in "01" for c in bits_part):
            raise ValueError(f"Malformed bit string '{bits_part}' for review {review_num}")

        results[review_num] = {
            "review_number": review_num,
            **{key: bits_part[i] == "1" for i, key in enumerate(CATEGORY_KEYS)},
        }

    missing = valid_numbers - set(results.keys())
    if missing:
        raise ValueError(f"Model skipped reviews: {sorted(missing)}")

    return [results[num] for num, _ in batch]


# ==============================================================================
# BATCH PROCESSOR
# Calls the API for a single batch with retry logic.
# On total failure, fills the batch with None values so the run can continue.
# ==============================================================================
def process_batch(batch: list[tuple], client) -> list[dict]:
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw = call_gemini(build_prompt(batch), client)
            return parse_response(raw, batch)
        except Exception as e:
            last_error = e
            print(f"\n[WARN] Attempt {attempt}/{MAX_RETRIES} failed: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)

    print(f"[ERROR] All retries exhausted for batch — filling with None.")
    return [{"review_number": num, **{k: None for k in CATEGORY_KEYS}} for num, _ in batch]


# ==============================================================================
# RESUME HELPER
# Scans the output directory for already-processed review numbers so that
# interrupted runs can be resumed without re-processing completed batches.
# ==============================================================================
def get_processed_numbers(output_dir: str) -> set:
    processed = set()
    if not os.path.isdir(output_dir):
        return processed

    for fname in os.listdir(output_dir):
        if fname.startswith("batch_") and fname.endswith(".csv"):
            try:
                df = pd.read_csv(os.path.join(output_dir, fname))
                processed.update(df["review_number"].dropna().astype(int).tolist())
            except Exception:
                pass

    return processed


# ==============================================================================
# DATA LOADER
# Reads a sheet from the input Excel file and returns clean (review_number, text)
# pairs, filtering out any rows with empty review text.
# ==============================================================================
def load_reviews(sheet_name: str) -> list[tuple]:
    df = pd.read_excel(INPUT_XLSX, sheet_name=sheet_name)
    df = df[["Review Number", "Review Text"]].copy()
    df["Review Text"] = df["Review Text"].fillna("").astype(str).str.strip()
    df = df[df["Review Text"] != ""].reset_index(drop=True)
    print(f"[INFO] {len(df)} valid reviews loaded from '{sheet_name}'.")
    return list(zip(df["Review Number"], df["Review Text"]))


# ==============================================================================
# RESULTS SAVER
# Saves a batch's results to a numbered CSV file in the output directory.
# ==============================================================================
def save_batch(results: list[dict], output_dir: str, batch_index: int):
    output_columns = ["review_number"] + CATEGORY_KEYS
    out_path = os.path.join(output_dir, f"batch_{batch_index}.csv")
    pd.DataFrame(results)[output_columns].to_csv(out_path, index=False)


# ==============================================================================
# MERGER
# Combines all per-batch CSVs into a single final CSV for the sheet.
# Deduplicates by review_number in case of any overlap from resume runs.
# ==============================================================================
def merge_batch_files(output_dir: str, sheet_name: str) -> str:
    batch_files = sorted(
        [f for f in os.listdir(output_dir) if f.startswith("batch_") and f.endswith(".csv")],
        key=lambda x: int(x.replace("batch_", "").replace(".csv", "")),
    )
    merged_df = pd.concat(
        [pd.read_csv(os.path.join(output_dir, f)) for f in batch_files],
        ignore_index=True,
    ).drop_duplicates(subset=["review_number"])

    out_path = os.path.join(output_dir, f"{sheet_name}_ALL.csv")
    merged_df.to_csv(out_path, index=False)
    return out_path


# ==============================================================================
# MAIN PIPELINE
# Iterates over each sheet, classifies all unprocessed reviews in batches,
# and saves a merged CSV at the end. Supports resuming interrupted runs.
# ==============================================================================
def run_pipeline():
    if not GEMINI_API_KEY:
        raise EnvironmentError("GEMINI_API_KEY not found. Add it to your .env file.")

    client = genai.Client(api_key=GEMINI_API_KEY)

    for sheet_name in SHEETS:
        print(f"\n{'='*55}\n  Sheet: {sheet_name}\n{'='*55}")

        # Load reviews and skip any already processed
        all_rows     = load_reviews(sheet_name)
        output_dir   = f"{sheet_name}_results"
        os.makedirs(output_dir, exist_ok=True)
        already_done = get_processed_numbers(output_dir)

        if already_done:
            print(f"[INFO] Resuming — skipping {len(already_done)} already-processed reviews.")
            all_rows = [(num, text) for num, text in all_rows if num not in already_done]

        if not all_rows:
            print("[INFO] All reviews already processed.")
            continue

        # Split into batches
        batches       = [all_rows[i:i + BATCH_SIZE] for i in range(0, len(all_rows), BATCH_SIZE)]
        existing_count = len([f for f in os.listdir(output_dir) if f.startswith("batch_") and f.endswith(".csv")])
        print(f"[INFO] {len(all_rows)} reviews → {len(batches)} batches.")

        # Process each batch and save incrementally
        with tqdm(total=len(batches), unit="batch") as pbar:
            for i, batch in enumerate(batches):
                results = process_batch(batch, client)
                save_batch(results, output_dir, existing_count + i + 1)
                pbar.update(1)

        # Merge all batch files into one final CSV
        final_path = merge_batch_files(output_dir, sheet_name)
        print(f"[DONE] Results saved → '{final_path}'")

    print(f"\n{'='*55}\n  ALL SHEETS COMPLETE\n{'='*55}")


# ==============================================================================
# TEST RUN
# Sends a small fixed batch through the full pipeline (API call + parser)
# and compares the output against known-correct labels.
# Use this to verify the model and prompt are working before a full run.
# ==============================================================================
def test_run():
    print("\n=== TEST RUN ===\n")

    if not GEMINI_API_KEY:
        raise EnvironmentError("GEMINI_API_KEY not found. Add it to your .env file.")

    client = genai.Client(api_key=GEMINI_API_KEY)

    test_batch = [
        (9001, "I had the absolute worst experience with this app. I book movers and packers way in advance and so I made required arrangements. 10 minutes before the pickup I was told that they have just sent the mover. I kept requesting customer support to take care of it and they kept delaying it and putting me on hold. The customer support is especially bad, because you can't reach out to them. Only they can, at their own leisure. Happened again the next day when I just tried to book movers."),
        (9002, "I had a very disappointing experience with the moving service. Although the app is convenient for booking, my scheduled mini truck for 4:30 pm never arrived on time. I spent almost an hour on customer care, and multiple partners were assigned one after another, each promising to come within an hour but eventually cancelling. After 3–4 such cancellations, the truck finally showed up only at 10 pm. While the customer care team stayed active, the overall experience was extremely painful."),
        (9003, "Booked relocation services for the second time and yet again it was a horrible experience. 1. Unprofessional staff (mostly teenagers) 2. Damage products while loading- un loading. 3. Too much delay. 4. Hidden charges and expensive. 5. Staff asking for tips nothing less than 10% each, of the total package value. 6. No support from the customer service. Never gonna use the services again, neither I recommend it to anyone."),
        (9004, "Packers and movers while booking be very very careful about the service provider. They will not deliver the items in the list. They miss handle your things and you will find items missing. BEWARE and be very very carefully.. Customer care is useless they don't even care on your missing items. Resolve my case already spent hours together on customer care...they will not resolve"),
        (9005, "Recently booked packers and movers, with single layer protection film and all the details. Porter agent who come is totally clueless why he come and what was the requirement. Also come with nothing but box. I have to done all the packing. Very unpleasant behaviour even the customer care support response was pathetic when it was raised to them. Better to avoid packer and movers service."),
        (9006, "Worst service!! I have booked a packers and movers service from this app and the person was no show at the time of pick up. I tried reaching their customer service but couldn't reach them. No one from the porter called me and told me the reason of non delivery of the service and then I had to shift my luggage at night with some other packers service which charged me exorbitantly high."),
        (9007, "I used happy home packers and movers service through Porter but their service was terrible. They overcharged on top of what I paid to porter. Apart from overcharging they damaged a lot of my goods. Did not even bother informing me. And kept asking for more money. When I informed porter about this incident I was made sure by porter that they will follow up but porter did nothing. It's absolutely ridiculous. Will never trust porter again for moving. Very unreliable and unprofessional."),
        (9008, "Worst customer service. Booked packers and movers service and after that there was no communication from porter..I submitted ticket to cancel the request and even callback call registered, but no response. My cancel request closed without taking any action. No response to email. I am going to take legal action but want to warn other customers about porter zero service Edit- I shared my concern to the email provided, but as expected, no response."),
        (9009, "I recently booked the packers and movers of nobrokers, Before booking I asked for 14ft vehicle with premium packing then I paid the amount, but on the day i received a 10 to 11 ft vehicle and they don't even do normal packing, put cello tape on my washing machine and stacked many boxed on the glass. I informed the nobroker team about the situation that my listed items won't fit in this vehicle and also they haven't doing any premium packing, all they replied was our team will take care of it."),
    ]

    expected = {
        9001: "0010010000",
        9002: "0001000000",
        9003: "1001110010",
        9004: "0100010000",
        9005: "0000011100",
        9006: "0010010000",
        9007: "1000110000",
        9008: "0000010000",
        9009: "0000010101",
    }

    raw = call_gemini(build_prompt(test_batch), client)
    print(f"Raw output:\n{'-'*40}\n{raw.strip()}\n{'-'*40}\n")

    try:
        results = parse_response(raw, test_batch)

        total_bits     = 0
        correct_bits   = 0
        false_positive = 0
        false_negative = 0
        reviews_correct = 0

        for row in results:
            rn  = row["review_number"]
            got = "".join("1" if row[k] else "0" for k in CATEGORY_KEYS)
            exp = expected[rn]

            review_correct = got == exp
            if review_correct:
                reviews_correct += 1

            print(f"  {'✓' if review_correct else '✗'} Review {rn}: got [{got}]  expected [{exp}]")

            for i, k in enumerate(CATEGORY_KEYS):
                g, e = got[i], exp[i]
                total_bits += 1
                if g == e:
                    correct_bits += 1
                elif g == "1" and e == "0":
                    false_positive += 1
                    print(f"      └ {k}: FALSE POSITIVE (got 1, expected 0)")
                elif g == "0" and e == "1":
                    false_negative += 1
                    print(f"      └ {k}: FALSE NEGATIVE (got 0, expected 1)")

        print(f"""
{'='*45}
  RESULTS SUMMARY
{'='*45}
  Reviews:   {reviews_correct}/{len(results)} correct ({100*reviews_correct/len(results):.1f}%)
  Bit-level: {correct_bits}/{total_bits} correct ({100*correct_bits/total_bits:.1f}% accuracy)
  ├─ False positives: {false_positive} ({100*false_positive/total_bits:.1f}% of all bits)
  └─ False negatives: {false_negative} ({100*false_negative/total_bits:.1f}% of all bits)
{'='*45}""")

    except Exception as e:
        print(f"  ✗ Parse failed: {e}")

    print("\n=== TEST COMPLETE ===")


# ==============================================================================
# ENTRY POINT
# Run with: python classifier.py test       → sanity check (1 API call)
#           python classifier.py pipeline   → full classification run
# ==============================================================================
if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "pipeline"

    if mode == "test":
        test_run()
    elif mode == "pipeline":
        run_pipeline()
    else:
        print("Usage:")
        print("  python classifier.py test      # 9 reviews, verify model output")
        print("  python classifier.py pipeline  # full run with auto-resume")
