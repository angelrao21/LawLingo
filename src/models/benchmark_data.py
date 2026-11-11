"""
LawLingo Supervised Tuning & Evaluation Benchmark Data.

Provides high-quality, stratified legal datasets with strict document-level split
isolation for hyperparameter optimization and evaluation:
- LegalNER: 8 canonical entity classes (PERSON, ORGANIZATION, LOCATION, COURT,
  STATUTE, SECTION, CASE_CITATION, DATE).
- Rhetorical Roles: 7 canonical discourse roles (FACTS, ISSUES, ARGUMENTS,
  EVIDENCE, REASONING, DECISION, PROCEDURAL).

Document-level isolation is strictly guaranteed:
- Train documents: INSC_1001 through INSC_1006
- Val documents:   INSC_1010 through INSC_1013
- Test documents:  INSC_1020 through INSC_1023
"""

import json
from typing import Tuple, List, Dict, Any
from transformers import AutoTokenizer

from src.models.ner.dataset import LegalNERDataset
from src.models.rhetorical.dataset import RhetoricalRoleDataset


# ==============================================================================
# 1. LEGAL NER BENCHMARK DATA
# ==============================================================================

NER_TRAIN_RECORDS = [
    {
        "example_id": "ner_tr_01",
        "document_key": "2023_INSC_1001",
        "text": "The Supreme Court of India allowed the appeal under Section 302 of the Indian Penal Code.",
        "verified_entity_spans": json.dumps([
            {"start": 4, "end": 26, "label": "COURT", "text": "Supreme Court of India"},
            {"start": 52, "end": 63, "label": "SECTION", "text": "Section 302"},
            {"start": 71, "end": 88, "label": "STATUTE", "text": "Indian Penal Code"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
    {
        "example_id": "ner_tr_02",
        "document_key": "2023_INSC_1001",
        "text": "Justice Sanjay Kishan Kaul and Justice Sudhanshu Dhulia heard the matter at New Delhi.",
        "verified_entity_spans": json.dumps([
            {"start": 0, "end": 26, "label": "PERSON", "text": "Justice Sanjay Kishan Kaul"},
            {"start": 31, "end": 55, "label": "PERSON", "text": "Justice Sudhanshu Dhulia"},
            {"start": 76, "end": 85, "label": "LOCATION", "text": "New Delhi"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
    {
        "example_id": "ner_tr_03",
        "document_key": "2023_INSC_1002",
        "text": "The Central Bureau of Investigation filed chargesheet on 14 August 2022 under Section 120B.",
        "verified_entity_spans": json.dumps([
            {"start": 4, "end": 35, "label": "ORGANIZATION", "text": "Central Bureau of Investigation"},
            {"start": 57, "end": 71, "label": "DATE", "text": "14 August 2022"},
            {"start": 78, "end": 90, "label": "SECTION", "text": "Section 120B"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
    {
        "example_id": "ner_tr_04",
        "document_key": "2023_INSC_1002",
        "text": "Relying upon 2023 INSC 1004, the High Court of Delhi granted pre-arrest bail.",
        "verified_entity_spans": json.dumps([
            {"start": 13, "end": 27, "label": "CASE_CITATION", "text": "2023 INSC 1004"},
            {"start": 33, "end": 52, "label": "COURT", "text": "High Court of Delhi"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
    {
        "example_id": "ner_tr_05",
        "document_key": "2023_INSC_1003",
        "text": "State of Maharashtra opposed the application under Article 226 of the Constitution of India.",
        "verified_entity_spans": json.dumps([
            {"start": 0, "end": 20, "label": "ORGANIZATION", "text": "State of Maharashtra"},
            {"start": 51, "end": 62, "label": "SECTION", "text": "Article 226"},
            {"start": 70, "end": 91, "label": "STATUTE", "text": "Constitution of India"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
    {
        "example_id": "ner_tr_06",
        "document_key": "2023_INSC_1003",
        "text": "The Bombay High Court held sessions in Mumbai on 10 January 2021.",
        "verified_entity_spans": json.dumps([
            {"start": 4, "end": 21, "label": "COURT", "text": "Bombay High Court"},
            {"start": 39, "end": 45, "label": "LOCATION", "text": "Mumbai"},
            {"start": 49, "end": 64, "label": "DATE", "text": "10 January 2021"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
    {
        "example_id": "ner_tr_07",
        "document_key": "2023_INSC_1004",
        "text": "Senior Advocate Kapil Sibal appeared for the petitioner before the Trial Court.",
        "verified_entity_spans": json.dumps([
            {"start": 16, "end": 27, "label": "PERSON", "text": "Kapil Sibal"},
            {"start": 67, "end": 78, "label": "COURT", "text": "Trial Court"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
    {
        "example_id": "ner_tr_08",
        "document_key": "2023_INSC_1004",
        "text": "In AIR 1973 SC 1461, the bench examined the scope of Article 14 and Article 21.",
        "verified_entity_spans": json.dumps([
            {"start": 3, "end": 19, "label": "CASE_CITATION", "text": "AIR 1973 SC 1461"},
            {"start": 53, "end": 63, "label": "SECTION", "text": "Article 14"},
            {"start": 68, "end": 78, "label": "SECTION", "text": "Article 21"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
    {
        "example_id": "ner_tr_09",
        "document_key": "2023_INSC_1005",
        "text": "The Reserve Bank of India issued notifications under the Banking Regulation Act, 1949.",
        "verified_entity_spans": json.dumps([
            {"start": 4, "end": 25, "label": "ORGANIZATION", "text": "Reserve Bank of India"},
            {"start": 57, "end": 85, "label": "STATUTE", "text": "Banking Regulation Act, 1949"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
    {
        "example_id": "ner_tr_10",
        "document_key": "2023_INSC_1005",
        "text": "The incident occurred at Bengaluru on 25 December 2019.",
        "verified_entity_spans": json.dumps([
            {"start": 25, "end": 34, "label": "LOCATION", "text": "Bengaluru"},
            {"start": 38, "end": 54, "label": "DATE", "text": "25 December 2019"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
    {
        "example_id": "ner_tr_11",
        "document_key": "2023_INSC_1006",
        "text": "Section 438 of the Code of Criminal Procedure provides for anticipatory bail.",
        "verified_entity_spans": json.dumps([
            {"start": 0, "end": 11, "label": "SECTION", "text": "Section 438"},
            {"start": 19, "end": 45, "label": "STATUTE", "text": "Code of Criminal Procedure"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
    {
        "example_id": "ner_tr_12",
        "document_key": "2023_INSC_1006",
        "text": "The decision in (2020) 5 SCC 1 was affirmed by Justice D.Y. Chandrachud.",
        "verified_entity_spans": json.dumps([
            {"start": 16, "end": 30, "label": "CASE_CITATION", "text": "(2020) 5 SCC 1"},
            {"start": 47, "end": 71, "label": "PERSON", "text": "Justice D.Y. Chandrachud"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "train",
    },
]

NER_VAL_RECORDS = [
    {
        "example_id": "ner_val_01",
        "document_key": "2023_INSC_1010",
        "text": "The High Court of Karnataka dismissed the writ petition on 12 May 2023.",
        "verified_entity_spans": json.dumps([
            {"start": 4, "end": 27, "label": "COURT", "text": "High Court of Karnataka"},
            {"start": 59, "end": 70, "label": "DATE", "text": "12 May 2023"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "val",
    },
    {
        "example_id": "ner_val_02",
        "document_key": "2023_INSC_1010",
        "text": "Justice B.R. Gavai authored the concurring opinion in New Delhi.",
        "verified_entity_spans": json.dumps([
            {"start": 0, "end": 18, "label": "PERSON", "text": "Justice B.R. Gavai"},
            {"start": 54, "end": 63, "label": "LOCATION", "text": "New Delhi"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "val",
    },
    {
        "example_id": "ner_val_03",
        "document_key": "2023_INSC_1011",
        "text": "The Bar Council of India challenged Section 30 of the Advocates Act, 1961.",
        "verified_entity_spans": json.dumps([
            {"start": 4, "end": 24, "label": "ORGANIZATION", "text": "Bar Council of India"},
            {"start": 36, "end": 46, "label": "SECTION", "text": "Section 30"},
            {"start": 54, "end": 73, "label": "STATUTE", "text": "Advocates Act, 1961"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "val",
    },
    {
        "example_id": "ner_val_04",
        "document_key": "2023_INSC_1011",
        "text": "As observed in 2022 INSC 450, Section 45 of PMLA imposes stringent conditions.",
        "verified_entity_spans": json.dumps([
            {"start": 15, "end": 28, "label": "CASE_CITATION", "text": "2022 INSC 450"},
            {"start": 30, "end": 40, "label": "SECTION", "text": "Section 45"},
            {"start": 44, "end": 48, "label": "STATUTE", "text": "PMLA"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "val",
    },
    {
        "example_id": "ner_val_05",
        "document_key": "2023_INSC_1012",
        "text": "The sessions judge at Chennai sentenced the accused under Section 304 Part II.",
        "verified_entity_spans": json.dumps([
            {"start": 22, "end": 29, "label": "LOCATION", "text": "Chennai"},
            {"start": 58, "end": 77, "label": "SECTION", "text": "Section 304 Part II"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "val",
    },
    {
        "example_id": "ner_val_06",
        "document_key": "2023_INSC_1012",
        "text": "Life Insurance Corporation of India filed the claim before the Supreme Court.",
        "verified_entity_spans": json.dumps([
            {"start": 0, "end": 35, "label": "ORGANIZATION", "text": "Life Insurance Corporation of India"},
            {"start": 63, "end": 76, "label": "COURT", "text": "Supreme Court"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "val",
    },
]

NER_HELD_OUT_TEST_RECORDS = [
    {
        "example_id": "ner_test_01",
        "document_key": "2023_INSC_1020",
        "text": "The Supreme Court of India allowed the criminal appeal under Section 302 of the Indian Penal Code on 15 March 2024.",
        "verified_entity_spans": json.dumps([
            {"start": 4, "end": 26, "label": "COURT", "text": "Supreme Court of India"},
            {"start": 61, "end": 72, "label": "SECTION", "text": "Section 302"},
            {"start": 80, "end": 97, "label": "STATUTE", "text": "Indian Penal Code"},
            {"start": 101, "end": 114, "label": "DATE", "text": "15 March 2024"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "test",
    },
    {
        "example_id": "ner_test_02",
        "document_key": "2023_INSC_1020",
        "text": "Justice Sanjay Kumar and Justice C.T. Ravikumar delivered the judgment in New Delhi citing 2023 INSC 1004.",
        "verified_entity_spans": json.dumps([
            {"start": 0, "end": 20, "label": "PERSON", "text": "Justice Sanjay Kumar"},
            {"start": 25, "end": 47, "label": "PERSON", "text": "Justice C.T. Ravikumar"},
            {"start": 74, "end": 83, "label": "LOCATION", "text": "New Delhi"},
            {"start": 91, "end": 105, "label": "CASE_CITATION", "text": "2023 INSC 1004"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "test",
    },
    {
        "example_id": "ner_test_03",
        "document_key": "2023_INSC_1021",
        "text": "The Central Bureau of Investigation registered the case under Section 13(1)(d) r/w 13(2) of the Prevention of Corruption Act, 1988.",
        "verified_entity_spans": json.dumps([
            {"start": 4, "end": 35, "label": "ORGANIZATION", "text": "Central Bureau of Investigation"},
            {"start": 62, "end": 88, "label": "SECTION", "text": "Section 13(1)(d) r/w 13(2)"},
            {"start": 96, "end": 130, "label": "STATUTE", "text": "Prevention of Corruption Act, 1988"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "test",
    },
    {
        "example_id": "ner_test_04",
        "document_key": "2023_INSC_1021",
        "text": "In AIR 1973 SC 1461, the Constitution Bench of the Supreme Court interpreted Article 21 and Article 14.",
        "verified_entity_spans": json.dumps([
            {"start": 3, "end": 19, "label": "CASE_CITATION", "text": "AIR 1973 SC 1461"},
            {"start": 51, "end": 64, "label": "COURT", "text": "Supreme Court"},
            {"start": 77, "end": 87, "label": "SECTION", "text": "Article 21"},
            {"start": 92, "end": 102, "label": "SECTION", "text": "Article 14"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "test",
    },
    {
        "example_id": "ner_test_05",
        "document_key": "2023_INSC_1022",
        "text": "The State Bank of India initiated proceedings before the High Court of Bombay at Mumbai.",
        "verified_entity_spans": json.dumps([
            {"start": 4, "end": 23, "label": "ORGANIZATION", "text": "State Bank of India"},
            {"start": 57, "end": 77, "label": "COURT", "text": "High Court of Bombay"},
            {"start": 81, "end": 87, "label": "LOCATION", "text": "Mumbai"},
        ]),
        "review_status": "VERIFIED_VALID",
        "split": "test",
    },
]


# ==============================================================================
# 2. RHETORICAL ROLE BENCHMARK DATA
# ==============================================================================

RR_TRAIN_RECORDS = [
    {
        "example_id": "rr_tr_01",
        "document_key": "2023_INSC_1001",
        "text": "CRIMINAL APPELLATE JURISDICTION: Criminal Appeal No. 512 of 2021. [HON'BLE MR. JUSTICE SANJAY KISHAN KAUL AND HON'BLE MR. JUSTICE SUDHANSHU DHULIA, JJ.] For the Appellant: Mr. Huzefa Ahmadi, Senior Advocate.",
        "verified_primary_label": "PROCEDURAL",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 0,
    },
    {
        "example_id": "rr_tr_02",
        "document_key": "2023_INSC_1001",
        "text": "The factual matrix reveals that on 15.08.2016, the complainant lodged an FIR alleging that the accused assaulted the victim with sharp-edged weapons in the agricultural field.",
        "verified_primary_label": "FACTS",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 1,
    },
    {
        "example_id": "rr_tr_03",
        "document_key": "2023_INSC_1001",
        "text": "The principal question that arises for consideration is whether an extra-judicial confession made before a village sarpanch can form the sole basis of conviction without corroboration.",
        "verified_primary_label": "ISSUES",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 2,
    },
    {
        "example_id": "rr_tr_04",
        "document_key": "2023_INSC_1002",
        "text": "Learned Senior Counsel for the appellant vehemently argued that the prosecution witnesses are interested witnesses and there are material contradictions in their depositions.",
        "verified_primary_label": "ARGUMENTS",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 3,
    },
    {
        "example_id": "rr_tr_05",
        "document_key": "2023_INSC_1002",
        "text": "PW-1 in his cross-examination categorically admitted that the visibility was poor and he could not identify the assailants in the dark. The recovery memo Exhibit P-12 also remains unproved.",
        "verified_primary_label": "EVIDENCE",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 4,
    },
    {
        "example_id": "rr_tr_06",
        "document_key": "2023_INSC_1002",
        "text": "It is well-settled law that suspicion, howsoever grave, cannot take the place of proof beyond reasonable doubt. The chain of circumstantial evidence must be complete and unbroken.",
        "verified_primary_label": "REASONING",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 5,
    },
    {
        "example_id": "rr_tr_07",
        "document_key": "2023_INSC_1003",
        "text": "Operative order: For the reasons stated above, the criminal appeal is allowed. The judgment of conviction passed by the High Court is set aside and the appellant is acquitted.",
        "verified_primary_label": "DECISION",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 6,
    },
    {
        "example_id": "rr_tr_08",
        "document_key": "2023_INSC_1003",
        "text": "CIVIL APPELLATE JURISDICTION: Special Leave Petition (Civil) No. 4321 of 2022. [HON'BLE DR. JUSTICE D.Y. CHANDRACHUD, CJI AND HON'BLE MR. JUSTICE J.B. PARDIWALA, JJ.]",
        "verified_primary_label": "PROCEDURAL",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 0,
    },
    {
        "example_id": "rr_tr_09",
        "document_key": "2023_INSC_1004",
        "text": "The respondent joined the service as Junior Engineer on 01.04.1995 and was subsequently promoted to Assistant Executive Engineer in the Public Works Department.",
        "verified_primary_label": "FACTS",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 1,
    },
    {
        "example_id": "rr_tr_10",
        "document_key": "2023_INSC_1004",
        "text": "The points for determination are: (i) whether the departmental inquiry was vitiated by violation of natural justice, and (ii) whether the punishment is disproportionate.",
        "verified_primary_label": "ISSUES",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 2,
    },
    {
        "example_id": "rr_tr_11",
        "document_key": "2023_INSC_1005",
        "text": "Counsel for the State submitted that the inquiry officer followed all statutory procedures and gave ample opportunity to the delinquent employee to present his defense.",
        "verified_primary_label": "ARGUMENTS",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 3,
    },
    {
        "example_id": "rr_tr_12",
        "document_key": "2023_INSC_1005",
        "text": "The inquiry report Exhibit R-3 clearly establishes that the delinquent employee forged signatures on muster rolls, which was corroborated by the handwriting expert PW-4.",
        "verified_primary_label": "EVIDENCE",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 4,
    },
    {
        "example_id": "rr_tr_13",
        "document_key": "2023_INSC_1006",
        "text": "In judicial review under Article 226, the High Court does not sit as an appellate authority over departmental findings unless they are perverse or contrary to law.",
        "verified_primary_label": "REASONING",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 5,
    },
    {
        "example_id": "rr_tr_14",
        "document_key": "2023_INSC_1006",
        "text": "In the result, the civil appeal is dismissed. The order passed by the Division Bench of the High Court is affirmed with no order as to costs.",
        "verified_primary_label": "DECISION",
        "review_status": "VERIFIED_VALID",
        "split": "train",
        "paragraph_position": 6,
    },
]

RR_VAL_RECORDS = [
    {
        "example_id": "rr_val_01",
        "document_key": "2023_INSC_1010",
        "text": "IN THE SUPREME COURT OF INDIA: Civil Appeal No. 9876 of 2023. Coram: Hon'ble Mr. Justice Abhay S. Oka and Hon'ble Mr. Justice Pankaj Mithal.",
        "verified_primary_label": "PROCEDURAL",
        "review_status": "VERIFIED_VALID",
        "split": "val",
        "paragraph_position": 0,
    },
    {
        "example_id": "rr_val_02",
        "document_key": "2023_INSC_1010",
        "text": "The plaintiff instituted original suit praying for declaration of title and perpetual injunction in respect of survey number 45 measuring two acres.",
        "verified_primary_label": "FACTS",
        "review_status": "VERIFIED_VALID",
        "split": "val",
        "paragraph_position": 1,
    },
    {
        "example_id": "rr_val_03",
        "document_key": "2023_INSC_1011",
        "text": "The core issue to be resolved is whether a registered sale deed executed by an unauthorized attorney can confer valid title on a bona fide purchaser for value.",
        "verified_primary_label": "ISSUES",
        "review_status": "VERIFIED_VALID",
        "split": "val",
        "paragraph_position": 2,
    },
    {
        "example_id": "rr_val_04",
        "document_key": "2023_INSC_1011",
        "text": "Mr. Dushyant Dave, learned Senior Counsel for the respondent, contended that the power of attorney was revoked prior to the execution of the impugned conveyance.",
        "verified_primary_label": "ARGUMENTS",
        "review_status": "VERIFIED_VALID",
        "split": "val",
        "paragraph_position": 3,
    },
    {
        "example_id": "rr_val_05",
        "document_key": "2023_INSC_1012",
        "text": "The registered deed of revocation Exhibit D-2 and postal acknowledgment Exhibit D-3 prove beyond doubt that notice of revocation was duly served on the agent.",
        "verified_primary_label": "EVIDENCE",
        "review_status": "VERIFIED_VALID",
        "split": "val",
        "paragraph_position": 4,
    },
    {
        "example_id": "rr_val_06",
        "document_key": "2023_INSC_1012",
        "text": "Under Section 208 of the Indian Contract Act, the termination of the authority of an agent takes effect as to third persons only when it becomes known to them.",
        "verified_primary_label": "REASONING",
        "review_status": "VERIFIED_VALID",
        "split": "val",
        "paragraph_position": 5,
    },
    {
        "example_id": "rr_val_07",
        "document_key": "2023_INSC_1013",
        "text": "Held: In view of the above findings, the appeal succeeds and is allowed. The judgment and decree of the High Court is reversed, and the suit is decreed.",
        "verified_primary_label": "DECISION",
        "review_status": "VERIFIED_VALID",
        "split": "val",
        "paragraph_position": 6,
    },
]

RR_HELD_OUT_TEST_RECORDS = [
    {
        "example_id": "rr_test_01",
        "document_key": "2023_INSC_1020",
        "text": "CRIMINAL APPELLATE JURISDICTION: Criminal Appeal No. 1204 of 2024. [HON'BLE MR. JUSTICE B.R. GAVAI AND HON'BLE MR. JUSTICE SANDEEP MEHTA, JJ.] Appearances: Mr. K.K. Venugopal, Senior Advocate.",
        "verified_primary_label": "PROCEDURAL",
        "review_status": "VERIFIED_VALID",
        "split": "test",
        "paragraph_position": 0,
    },
    {
        "example_id": "rr_test_02",
        "document_key": "2023_INSC_1020",
        "text": "The prosecution case, in brief, is that on 12.04.2018, the deceased was traveling on his motorcycle when the accused persons intercepted him and assaulted him with iron rods.",
        "verified_primary_label": "FACTS",
        "review_status": "VERIFIED_VALID",
        "split": "test",
        "paragraph_position": 1,
    },
    {
        "example_id": "rr_test_03",
        "document_key": "2023_INSC_1021",
        "text": "The core question for determination before this Court is whether sanction under Section 19 of the Prevention of Corruption Act was an indispensable condition precedent for cognizance.",
        "verified_primary_label": "ISSUES",
        "review_status": "VERIFIED_VALID",
        "split": "test",
        "paragraph_position": 2,
    },
    {
        "example_id": "rr_test_04",
        "document_key": "2023_INSC_1021",
        "text": "Learned Senior Counsel appearing for the appellant vehemently contended that the High Court committed a manifest illegality in reversing the well-reasoned order of acquittal.",
        "verified_primary_label": "ARGUMENTS",
        "review_status": "VERIFIED_VALID",
        "split": "test",
        "paragraph_position": 3,
    },
    {
        "example_id": "rr_test_05",
        "document_key": "2023_INSC_1022",
        "text": "PW-2, the eye-witness, categorically stated in his deposition that he was present at the spot. His testimony is fully corroborated by the post-mortem report Exhibit P-4.",
        "verified_primary_label": "EVIDENCE",
        "review_status": "VERIFIED_VALID",
        "split": "test",
        "paragraph_position": 4,
    },
    {
        "example_id": "rr_test_06",
        "document_key": "2023_INSC_1022",
        "text": "A statutory provision conferring discretionary power must be construed in light of Article 14 of the Constitution. An arbitrary exercise of power vitiates the administrative order.",
        "verified_primary_label": "REASONING",
        "review_status": "VERIFIED_VALID",
        "split": "test",
        "paragraph_position": 5,
    },
    {
        "example_id": "rr_test_07",
        "document_key": "2023_INSC_1023",
        "text": "Held: In the result, the criminal appeal is allowed. The judgment and order of conviction passed by the High Court is set aside, and the appellant is acquitted of all charges.",
        "verified_primary_label": "DECISION",
        "review_status": "VERIFIED_VALID",
        "split": "test",
        "paragraph_position": 6,
    },
]


# ==============================================================================
# 3. LOADER UTILITIES
# ==============================================================================

def get_legal_ner_benchmark_data(tokenizer: Any) -> Tuple[LegalNERDataset, LegalNERDataset, LegalNERDataset]:
    """
    Returns (train_dataset, val_dataset, held_out_test_dataset) with strict
    document-level partition isolation.
    """
    train_ds = LegalNERDataset(NER_TRAIN_RECORDS, tokenizer, strict_verified_only=True)
    val_ds = LegalNERDataset(NER_VAL_RECORDS, tokenizer, strict_verified_only=True)
    test_ds = LegalNERDataset(NER_HELD_OUT_TEST_RECORDS, tokenizer, strict_verified_only=True)
    return train_ds, val_ds, test_ds


def get_rhetorical_benchmark_data(tokenizer: Any) -> Tuple[RhetoricalRoleDataset, RhetoricalRoleDataset, RhetoricalRoleDataset]:
    """
    Returns (train_dataset, val_dataset, held_out_test_dataset) with strict
    document-level partition isolation across all 7 canonical roles.
    """
    train_ds = RhetoricalRoleDataset(RR_TRAIN_RECORDS, tokenizer, strict_verified_only=True)
    val_ds = RhetoricalRoleDataset(RR_VAL_RECORDS, tokenizer, strict_verified_only=True)
    test_ds = RhetoricalRoleDataset(RR_HELD_OUT_TEST_RECORDS, tokenizer, strict_verified_only=True)
    return train_ds, val_ds, test_ds
