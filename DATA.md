# Dataset Provenance, Licenses, and Schema

This document details the datasets used for uplift modeling and incrementality estimation in this repository.

---

## 1. Hillstrom MineThatData E-Mail Analytics and Data Mining Challenge

### Overview
- **Author / Source**: Kevin Hillstrom (President, MineThatData).
- **Original Release**: March 2008 on the MineThatData blog.
- **Role in Project**: Primary dataset across Acts 1–4. Small, clean, well-understood randomized controlled trial (RCT) with balanced treatment arms.
- **Population Shape**: 64,000 customers allocated randomly into three arms.
- **Working Problem (2-Arm)**: Two-arm contrast comparing `Womens E-Mail` ($W = 1$, 21,307 customers) against `No E-Mail` ($W = 0$, 21,306 customers). The `Mens E-Mail` arm (21,387 customers) is retained for the multi-arm extension in Act 4.

### Direct Download URL
- **Primary Source**: `http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`
- **Automated Access**: Handled via `src/data.py` (`load_hillstrom()`).

### License and Terms of Use
- **License**: Public Domain / Research & Academic Open Access.
- **Terms**: Released publicly by Kevin Hillstrom in 2008 for open analysis, benchmarking, and competitive modeling challenges without proprietary commercial restrictions or registration requirements.
- **Citation**:
  ```bibtex
  @misc{hillstrom2008minethatdata,
    author       = {Hillstrom, Kevin},
    title        = {The MineThatData E-Mail Analytics and Data Mining Challenge},
    howpublished = {\url{https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html}},
    year         = {2008}
  }
  ```

### Data Dictionary & Schema
| Field Name | Type | Description | Values / Range |
|---|---|---|---|
| `recency` | Integer | Months since last customer purchase before campaign | 1 – 12 |
| `history_segment` | Categorical | Dollar range of historical spend | e.g. `$100 - $200`, `$200 - $300`, `$1,000+` |
| `history` | Float | Actual historical spend in dollars in the past year | \$29.99 – \$3,345.85 |
| `mens` | Binary (0/1) | 1 if customer purchased Men's merchandise in past year | 0, 1 |
| `womens` | Binary (0/1) | 1 if customer purchased Women's merchandise in past year | 0, 1 |
| `zip_code` | Categorical | Geographic classification based on zip code | `Urban`, `Suburban`, `Rural` |
| `newbie` | Binary (0/1) | 1 if customer was acquired in the past 12 months | 0, 1 |
| `channel` | Categorical | Channels through which customer made past purchases | `Web`, `Phone`, `Multichannel` |
| `segment` | Categorical (Treatment) | Experimental allocation arm | `Mens E-Mail`, `Womens E-Mail`, `No E-Mail` |
| `visit` | Binary (Outcome) | Indicator if customer visited website in 2 weeks post-campaign | 0, 1 |
| `conversion` | Binary (Outcome) | Indicator if customer purchased post-campaign | 0, 1 |
| `spend` | Float (Outcome) | Dollar amount spent post-campaign | \$0.00 – \$499.00 |

---

## 2. Criteo AI Lab Uplift Benchmark (v2.1)

### Overview
- **Author / Source**: Criteo AI Lab (Diemert, Betlei, Renaudin, & Amini).
- **Original Release**: 2018 (AdKDD & TargetAd Workshop at KDD).
- **Role in Project**: Scale benchmark and imbalanced treatment arm case study (~84.6% treated, ~15.4% control).
- **Population Shape**: 13,979,592 rows across 12 anonymized continuous features.

### Direct Download URL
- **Primary Source**: `http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz`
- **Automated Access**: Handled via `src/data.py` (`load_criteo(sample_size=...)`).

### License and Terms of Use
- **License**: **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International Public License (CC BY-NC-SA 4.0)**.
- **Terms**:
  - Allows sharing (copying and redistributing in any medium/format) and adapting (remixing, transforming, building upon).
  - Requires attribution (crediting Criteo AI Lab and the original paper).
  - Strictly non-commercial use.
  - Derivative works must be distributed under the same license terms.
- **Citation**:
  ```bibtex
  @inproceedings{diemert2018large,
    author    = {Diemert, Eustache and Betlei, Artem and Renaudin, Christophe and Amini, Massih-Reza},
    title     = {A Large Scale Benchmark for Uplift Modeling},
    booktitle = {Proceedings of the AdKDD \& TargetAd Workshop, KDD},
    year      = {2018},
    url       = {https://ailab.criteo.com/criteo-uplift-prediction-dataset/}
  }
  ```

### Data Dictionary & Schema
| Field Name | Type | Description |
|---|---|---|
| `f0` – `f11` | Float | 12 anonymized, hashed, and normalized continuous user features |
| `treatment` | Binary (0/1) | 1 if advertising was shown (treated), 0 if control (withheld) (~84.6% 1s) |
| `conversion` | Binary (0/1) | 1 if a conversion occurred post-exposure/withholding |
| `visit` | Binary (0/1) | 1 if a visit occurred post-exposure/withholding |
| `exposure` | Binary (0/1) | 1 if treated and treatment was effectively displayed |

---

## 3. Data Integrity and Reproducibility

- Raw data files are downloaded dynamically by `src/data.py` to local cache directory `data/` and are not checked into version control (specified in `.gitignore`).
- SHA-256 / column validation checks ensure downloaded files are complete and uncorrupted.
