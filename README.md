# Customer Pain-Point Analysis & AI Classification Pipeline

This project analyzes customer complaints in India’s Packers & Movers industry to find where service failures happen most often and where a new logistics startup can create value.

## Objective

Identify and quantify key service failures across tech platforms and local vendors using AI-based complaint classification.

## Business Context

India’s relocation market is large and mostly unorganized. It works in two main ways:

- **Tech platforms** like Porter and NoBroker that take bookings online but depend on local vendors for delivery
- **Local vendors** that operate directly with customers, often with limited digital systems and low accountability

For a new startup, the main question is simple:

**Where are both of these models failing customers, and what should a better service model solve first?**

## Methodology

### 1. Data Collection

Reviews were collected from two sources:

- **Tech platforms**: Google Play Store reviews for Porter and NoBroker
- **Local vendors**: Google Maps reviews for packer and mover companies in Bengaluru


### 2. Data Filtering

To ensure high-quality complaint data:

- Removed reviews about unrelated services like brokerage, logistics-only work, and truck rentals
- Kept only **1-star and 2-star reviews**
- Removed reviews with fewer than **10 words**

After filtering, the final dataset had **7,497 complaint reviews**:

- **Porter & NoBroker**: 3,607 reviews
- **Local Bengaluru vendors**: 3,890 reviews

### 3. AI Classification

Google Gemini 2.5 Flash API was used to classify reviews. The model was asked to:

- mark only complaints that were clearly mentioned
- avoid guessing or assuming
- assign multiple labels when needed
- return structured output for analysis

This helped convert raw reviews into complaint counts that could be compared across both business models.

## Results

### Tech Platforms: Porter & NoBroker  
**Negative reviews analyzed: 3,607**

| Rank | Complaint Category | Mentions | % of Reviews |
|------|--------------------|----------|--------------|
| 1 | Customer Support Failure | 1,968 | 54.6% |
| 2 | Service Non-Fulfillment | 861 | 23.9% |
| 3 | Financial Extortion | 822 | 22.8% |
| 4 | Asset Damage | 744 | 20.6% |
| 5 | Timing & Delays | 679 | 18.8% |
| 6 | Vendor and Labor Behaviour | 543 | 15.1% |
| 7 | On-Ground Staff Incompetence | 529 | 14.7% |
| 8 | Inadequate Logistics & Resources | 341 | 9.5% |
| 9 | Theft & Loss | 324 | 9.0% |
| 10 | Packing Material Quality | 195 | 5.4% |

### Local Bengaluru Vendors  
**Negative reviews analyzed: 3,890**

| Rank | Complaint Category | Mentions | % of Reviews |
|------|--------------------|----------|--------------|
| 1 | Customer Support Failure | 1,850 | 48.0% |
| 2 | Asset Damage | 1,529 | 39.3% |
| 3 | Financial Extortion | 1,202 | 30.9% |
| 4 | Vendor and Labor Behaviour | 1,127 | 29.0% |
| 5 | Timing & Delays | 1,016 | 26.1% |
| 6 | On-Ground Staff Incompetence | 955 | 24.6% |
| 7 | Service Non-Fulfillment | 733 | 18.8% |
| 8 | Theft & Loss | 678 | 17.4% |
| 9 | Inadequate Logistics & Resources | 545 | 14.0% |
| 10 | Packing Material Quality | 350 | 9.0% |

## Key Insights

### 1. Customer support is the biggest problem

Support failure was the top complaint in both models.

- Tech platforms: **54.6%**
- Local vendors: **48.0%**

This shows that customers often do not get proper help when something goes wrong.

### 2. Tech platforms fail more on service delivery

Tech platforms had a higher rate of booking failures and cancellations.

- Service non-fulfillment was **23.9%** for tech platforms
- It was **18.8%** for local vendors

This means online platforms promise more than they can reliably deliver.

### 3. Payment issues are common in both models

Many customers reported:

- hidden charges
- forced tips
- price changes during the move

This shows that pricing transparency is still weak in this industry.

### 4. Tech platforms reduce some physical risks

Compared to local vendors, tech platforms had lower complaint rates for:

- **Asset damage**
- **Bad labor behavior**
- **Theft and loss**

So, they do better in controlling execution quality, but they still fail on support and reliability.

## Market Gaps & Opportunity Areas

The data reveals three high-impact failure points where both models underperform:

### 1. Support Resolution Failure (48-54% complaint rate)
- **Finding:** More than half of tech platform customers report unresolved support issues
- **Gap:** Platforms mediate between customer and vendor but lack authority to resolve vendor-created problems
- **Opportunity:** Any model with direct operational control over issue resolution gains immediate differentiation

### 2. Service Reliability Crisis (23.9% vs 18.8%)
- **Finding:** Tech platforms have 27% higher no-show rates than local vendors
- **Gap:** Platforms overpromise capacity they don't directly control
- **Opportunity:** Reserve capacity or direct fleet ownership could eliminate fulfillment failures

### 3. Payment Transparency Vacuum (22-31% across both models)
- **Finding:** 1-in-4 customers face hidden charges or mid-transit price changes
- **Gap:** Industry-wide absence of binding pricing commitments
- **Opportunity:** Fixed, locked-in pricing with contractual enforcement could solve systemic trust deficit

**Core Insight:**  
Tech platforms reduce execution risk (47% fewer damage complaints) through vendor filtering, but create worse post-service outcomes (+14% support failures) due to accountability gaps. New entrants must choose: improve aggregator controls OR own operations end-to-end.


## Repository Structure

```bash
├── README.md                                       # Project documentation
├── env.example                                     # Template for environment variables (Gemini API key)
├── requirements.txt                                # Python dependencies
├── classifier.py                                   # Gemini API classification pipeline script
├── google_store.ipynb                              # Google Play Store scraping and data filtering notebook
├── local_players.ipynb                             # Google Maps scraping and data filtering notebook
├── reviews.xlsx                                    # Cleaned input dataset for LLM
├── Customer_Reviews_Analysis_Results.xlsx          # Final output analysis table and charts
├── Google Maps Extractor/                          # Raw extracted reviews from Google Maps (local vendors)
├── local_player_reviews_blr_maps_results/          # Gemini API batch classification results (local vendors)
│   ├── batch_001.json                              # Classified reviews batch 1
│   ├── batch_002.json                              # Classified reviews batch 2
│   └── ...                                         # Additional batch files
└── tech_player_reviews_play_store_results/         # Gemini API batch classification results (tech platforms)
    ├── batch_001.json                              # Classified reviews batch 1
    ├── batch_002.json                              # Classified reviews batch 2
    └── ...                                         # Additional batch files
```