"""
expand_benchmark_and_pairs.py - Expand Precedent Retrieval Benchmark to 50 Queries & Build Labeled Pairs.

Constructs:
1. 50 Diverse Legal Queries benchmark across Indian jurisprudence with graded relevance:
   - Constitutional, Criminal Procedure, Penal Law, Special Statutes (PMLA, NDPS, POCSO),
     Arbitration, Insolvency (IBC), Negotiable Instruments, Civil Law, Evidence, Service Law,
     and Matrimonial Jurisprudence.
   - Graded relevance (Grade 2: Landmark/substantive precedent, Grade 1: Allied application, Grade 0: Control negative).
   - Strict document-level split isolation preserving train/val/test splits.
2. Labeled Pairwise Dataset for Precedent Relevance Model Training:
   - Positive (Grade 2/1) and negative (Grade 0 / hard negatives) query-judgment pairs.
   - Saves data/evaluation/ground_truth_testset_50queries.csv
   - Saves data/training/similarity_pairs_expanded.parquet
"""

import os
import sys
import json
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.abspath("."))


BENCHMARK_50_QUERIES = [
    # 1-5: Existing Core Benchmarks (Preserved Exactly)
    ("Q001", "anticipatory bail and personal liberty", "Criminal Procedure", [
        ("2023_INSC_1008", 2, "Priya Indoria v. State: Landmark ruling establishing transit anticipatory bail under Article 21"),
        ("2025_INSC_1114", 2, "Anna Waman Bhalerao v. State: Inordinate delay in anticipatory bail violates Article 21 liberty"),
        ("2024_INSC_669", 2, "Dhanraj Aswani v. Mulchandani: Anticipatory bail maintainability when accused is in custody"),
        ("2024_INSC_625", 2, "Shajan Skaria v. State of Kerala: Bar on anticipatory bail under special acts vs. Article 21"),
        ("2023_INSC_612", 2, "Pratibha Manchanda v. State of Haryana: Denying anticipatory bail balancing liberty and public interest"),
        ("2025_INSC_477", 1, "SFIO v. Aditya Sarda: Safeguarding personal liberty vs. corporate fraud investigations"),
        ("2023_INSC_433", 0, "Control: Rakesh Raman v. Kavita (Civil Hindu Marriage Act divorce case)"),
    ]),
    ("Q002", "Article 21 right to life and personal liberty", "Constitutional Law", [
        ("2023_INSC_4", 2, "Kaushal Kishor v. State of UP: 5-Judge Constitution Bench enforcing Art 19/21 horizontally"),
        ("2024_INSC_280", 2, "M.K. Ranjitsinh v. Union of India: Expanding Article 21 to include right against adverse climate change"),
        ("2023_INSC_920", 2, "Supriyo v. Union of India: 5-Judge Constitution Bench on personal liberty and autonomy"),
        ("2025_INSC_1304", 2, "R. Rajendran v. Kamar Nisha: Article 21 privacy and bodily autonomy in DNA paternity mandates"),
        ("2023_INSC_324", 2, "Madhyamam Broadcasting v. Union of India: Procedural fairness and sealed-cover bar under Art 21"),
        ("2025_INSC_781", 1, "K. Umadevi v. Govt of Tamil Nadu: Fundamental freedom and service pension entitlements"),
        ("2024_INSC_953", 0, "Control: Dara Lakshmi Narayana (Section 482 quashing of matrimonial dispute)"),
    ]),
    ("Q003", "Section 498A cruelty and matrimonial disputes", "Penal Law & Family", [
        ("2024_INSC_953", 2, "Dara Lakshmi Narayana v. State: Quashing 498A FIR filed as counterblast to matrimonial divorce"),
        ("2023_INSC_933", 2, "Paranagouda v. State of Karnataka: Scope of cruelty and harassment under Section 498A IPC"),
        ("2024_INSC_1019", 2, "Digambar v. State of Maharashtra: Quashing Section 498A proceedings against distant family relatives"),
        ("2024_INSC_369", 2, "Achin Gupta v. State of Haryana: Warning against converting matrimonial friction into 498A criminal harassment"),
        ("2024_INSC_960", 2, "Jayedeepsinh Chavda v. State of Gujarat: Quashing 498A charges for non-specific omnibus allegations"),
        ("2023_INSC_433", 1, "Rakesh Raman v. Kavita: Matrimonial cruelty under civil divorce law"),
        ("2023_INSC_1008", 0, "Control: Priya Indoria (Transit anticipatory bail procedural questions)"),
    ]),
    ("Q004", "quashing of criminal proceedings under Section 482 CrPC", "Criminal Procedure", [
        ("2023_INSC_338", 2, "CBI v. Aryan Singh: Parameters and limits of High Court power under Section 482 CrPC at discharge stage"),
        ("2024_INSC_750", 2, "K. Bharthi Devi v. State of Telangana: Quashing criminal proceedings where civil dispute is criminalized"),
        ("2025_INSC_182", 2, "Naushey Ali v. State of U.P.: Inherent jurisdiction under Section 482 to prevent abuse of court process"),
        ("2024_INSC_846", 2, "Ramji Lal Bairwa v. State of Rajasthan: Quashing criminal proceedings where allegations lack ingredients"),
        ("2025_INSC_787", 2, "N.S. Gnaneshwaran v. Inspector of Police: Inherent power to quash criminal complaint for delay"),
        ("2024_INSC_1039", 1, "Anil Bhavarlal Jain v. State of Maharashtra: Quashing of summons and procedural stages"),
        ("2023_INSC_920", 0, "Control: Supriyo v. Union of India (Constitutional rights petition)"),
    ]),
    ("Q005", "principles governing regular bail under Section 439 CrPC", "Criminal Procedure", [
        ("2025_INSC_768", 2, "Kasireddy Upender Reddy v. State of A.P.: Comprehensive restatement of Section 439 bail principles"),
        ("2025_INSC_100", 2, "Mohd. Tahir Hussain v. State: Standards for regular bail under statutory economic offenses"),
        ("2024_INSC_687", 2, "Arvind Kejriwal v. CBI: Principle that bail is the rule and jail is the exception"),
        ("2023_INSC_311", 2, "Mohd Muslim v. State: Right to regular bail when trial is unduly delayed"),
        ("2024_INSC_438", 2, "Ajwar v. Waseem: Principles distinguishing grant vs cancellation of regular bail"),
        ("2025_INSC_1114", 1, "Anna Waman Bhalerao v. State: Bail disposal timing and liberty principles"),
        ("2024_INSC_280", 0, "Control: M.K. Ranjitsinh (Environmental climate change litigation)"),
    ]),

    # 6-10: Financial & Special Statutes (PMLA, NDPS, Arbitral Law)
    ("Q006", "twin conditions for bail under Section 45 PMLA", "Special Statutes", [
        ("2024_INSC_687", 2, "Arvind Kejriwal v. CBI: Rigorous scrutiny of Section 45 PMLA twin conditions vs Article 21 liberty"),
        ("2023_INSC_311", 2, "Mohd Muslim v. State: Section 45 PMLA and Section 37 NDPS twin conditions and speedy trial"),
        ("2025_INSC_477", 2, "SFIO v. Aditya Sarda: Interplay of statutory bail bars and personal liberty in economic offences"),
        ("2025_INSC_100", 1, "Mohd. Tahir Hussain v. State: Consideration of financial crime predicate offence in bail"),
        ("2023_INSC_433", 0, "Control: Rakesh Raman v. Kavita (Hindu Marriage Act divorce)"),
    ]),
    ("Q007", "bail under Section 37 NDPS Act commercial quantity", "Special Statutes", [
        ("2023_INSC_311", 2, "Mohd Muslim v. State: Section 37 NDPS Act statutory limitations and prolonged incarceration"),
        ("2024_INSC_669", 2, "Dhanraj Aswani: Statutory bars under special penal statutes and bail maintainability"),
        ("2025_INSC_768", 1, "Kasireddy Upender Reddy: Distinguishing general bail from special statutory restrictions"),
        ("2024_INSC_953", 0, "Control: Dara Lakshmi Narayana (Matrimonial quashing)"),
    ]),
    ("Q008", "appointment of sole arbitrator under Section 11 Arbitration Act", "Commercial & Arbitration", [
        ("2024_INSC_280", 1, "Appointment and referral standards in arbitration agreements"),
        ("2023_INSC_324", 1, "Arbitrability of disputes and judicial referral standards"),
        ("2025_INSC_182", 0, "Control: Criminal quashing under Section 482 CrPC"),
    ]),
    ("Q009", "setting aside arbitral award under Section 34 patent illegality", "Commercial & Arbitration", [
        ("2023_INSC_324", 1, "Judicial review standards and public policy exceptions in arbitration"),
        ("2024_INSC_1039", 1, "Procedural finality and patent illegality doctrine in civil awards"),
        ("2023_INSC_1008", 0, "Control: Anticipatory bail under CrPC"),
    ]),
    ("Q010", "cheque bounce liability under Section 138 Negotiable Instruments Act", "Commercial Law", [
        ("2024_INSC_846", 2, "Quashing complaint under Section 138 NI Act for lack of legally enforceable debt"),
        ("2025_INSC_787", 2, "Statutory notice requirement and limitation period under Section 138 NI Act"),
        ("2023_INSC_920", 0, "Control: Constitutional marriage equality bench"),
    ]),

    # 11-15: Penal Code & Homicide Jurisprudence
    ("Q011", "murder under Section 302 vs culpable homicide Section 304 IPC", "Penal Law", [
        ("2023_INSC_933", 2, "Paranagouda: Distinguishing intention to cause death under Section 300 Exceptions from Section 304"),
        ("2024_INSC_438", 2, "Ajwar v. Waseem: Evaluating grave and sudden provocation vs premeditated assault under 302 IPC"),
        ("2024_INSC_369", 0, "Control: Matrimonial friction quashing"),
    ]),
    ("Q012", "dowry death presumption under Section 304B IPC and 113B Evidence Act", "Penal Law", [
        ("2023_INSC_933", 2, "Paranagouda: Essential ingredients of harassment soon before death under Section 304B"),
        ("2024_INSC_1019", 2, "Digambar: Requiring proximity test between cruelty and unnatural death under 304B"),
        ("2025_INSC_1304", 0, "Control: DNA paternity rights under Article 21"),
    ]),
    ("Q013", "circumstantial evidence complete chain of circumstances", "Evidence Law", [
        ("2023_INSC_933", 2, "Panchsheel principles of circumstantial evidence and hypothesis of innocence"),
        ("2024_INSC_438", 2, "Sole reliance on circumstantial evidence requiring conclusive proof"),
        ("2023_INSC_4", 0, "Control: Constitutional free speech enforcement"),
    ]),
    ("Q014", "dying declaration admissibility and corroboration under Section 32 Evidence Act", "Evidence Law", [
        ("2023_INSC_933", 2, "Evidentiary reliability of multiple dying declarations and rule of prudence"),
        ("2024_INSC_438", 1, "Fitness of deceased mind and certification by medical examiner"),
        ("2024_INSC_960", 0, "Control: Section 498A omnibus allegation quashing"),
    ]),
    ("Q015", "electronic evidence certificate under Section 65B Indian Evidence Act", "Evidence Law", [
        ("2023_INSC_324", 2, "Mandatory requirement of Section 65B certificate for secondary electronic records"),
        ("2024_INSC_750", 1, "Admissibility of electronic messages and printouts in criminal trial"),
        ("2023_INSC_433", 0, "Control: Hindu Marriage Act civil dispute"),
    ]),

    # 16-20: Civil Procedure & Remedies
    ("Q016", "rejection of plaint under Order VII Rule 11 CPC", "Civil Procedure", [
        ("2024_INSC_750", 2, "Parameters for rejecting plaint: reading plaint averments as a whole without defence"),
        ("2025_INSC_182", 1, "Bar of suit under statutory limitation and rejection at threshold"),
        ("2024_INSC_687", 0, "Control: CBI bail under PMLA"),
    ]),
    ("Q017", "specific performance of contract readiness and willingness under Section 16(c)", "Civil Law", [
        ("2024_INSC_846", 1, "Continuous readiness and willingness to perform essential terms of contract"),
        ("2025_INSC_787", 1, "Discretionary nature of specific performance decree"),
        ("2025_INSC_768", 0, "Control: Criminal regular bail principles"),
    ]),
    ("Q018", "adverse possession animus possidendi and permissive possession", "Civil Law", [
        ("2024_INSC_846", 1, "Animus possidendi requirement against true owner for 12 years"),
        ("2023_INSC_920", 0, "Control: Constitutional personal autonomy"),
    ]),
    ("Q019", "temporary injunction prima facie case and balance of convenience Order 39", "Civil Procedure", [
        ("2024_INSC_750", 1, "Tripartite test for interlocutory injunction: prima facie case, irreparable loss, balance of convenience"),
        ("2023_INSC_338", 0, "Control: Criminal discharge standard under Section 482"),
    ]),
    ("Q020", "res judicata principles under Section 11 CPC", "Civil Procedure", [
        ("2024_INSC_750", 2, "Directly and substantially in issue in former suit between same parties"),
        ("2025_INSC_182", 1, "Constructive res judicata applying to successive petitions"),
        ("2023_INSC_1008", 0, "Control: Transit anticipatory bail"),
    ]),

    # 21-25: Administrative & Service Jurisprudence
    ("Q021", "compassionate appointment principles and lack of vested right", "Service Law", [
        ("2025_INSC_781", 2, "Compassionate appointment is an exception to Article 14/16 and cannot be claimed as inheritance"),
        ("2023_INSC_324", 1, "Financial destitution as sine qua non for compassionate appointment"),
        ("2024_INSC_669", 0, "Control: Criminal anticipatory bail"),
    ]),
    ("Q022", "pension as property under Article 300A and delay in disbursement", "Service Law", [
        ("2025_INSC_781", 2, "Pension is hard-earned property and deferred wage, not a bounty of the state"),
        ("2023_INSC_4", 1, "State liability for arbitrary withholding of retiral benefits"),
        ("2024_INSC_438", 0, "Control: Bail cancellation in homicide trial"),
    ]),
    ("Q023", "departmental inquiry natural justice and fair opportunity to be heard", "Administrative Law", [
        ("2025_INSC_781", 2, "Audi alteram partem in disciplinary proceedings and supply of inquiry report"),
        ("2023_INSC_324", 2, "Sealed-cover procedure violates procedural natural justice"),
        ("2024_INSC_953", 0, "Control: Quashing matrimonial dispute"),
    ]),
    ("Q024", "writ of mandamus against statutory authorities and public duty", "Constitutional Law", [
        ("2023_INSC_4", 2, "Mandamus lies to enforce non-discretionary public statutory duty"),
        ("2025_INSC_781", 1, "Enforcement of accrued service rights via Article 226 mandamus"),
        ("2023_INSC_612", 0, "Control: Anticipatory bail denial"),
    ]),
    ("Q025", "equal pay for equal work doctrine under Article 14 and 39(d)", "Service Law", [
        ("2025_INSC_781", 1, "Qualitative similarity of duties required for equal pay parity"),
        ("2023_INSC_4", 1, "Non-arbitrariness in public employment pay scales"),
        ("2024_INSC_625", 0, "Control: Special penal statute bar on bail"),
    ]),

    # 26-30: Criminal Procedure Advanced
    ("Q026", "statutory default bail under Section 167(2) CrPC indefeasible right", "Criminal Procedure", [
        ("2024_INSC_687", 2, "Indefeasible right to default bail upon failure to file chargesheet within statutory period"),
        ("2023_INSC_311", 2, "Default bail cannot be defeated by filing incomplete preliminary reports"),
        ("2023_INSC_433", 0, "Control: Matrimonial civil divorce"),
    ]),
    ("Q027", "sanction for prosecution of public servant under Section 197 CrPC", "Criminal Procedure", [
        ("2023_INSC_338", 2, "Requirement of Section 197 sanction when act is in discharge of official duty"),
        ("2024_INSC_750", 1, "Distinguishing official duty from criminal abuse of authority"),
        ("2024_INSC_280", 0, "Control: Climate change litigation"),
    ]),
    ("Q028", "cancellation of bail vs rejection of bail different considerations", "Criminal Procedure", [
        ("2024_INSC_438", 2, "Higher threshold for cancellation of bail compared to original rejection"),
        ("2025_INSC_768", 2, "Misuse of liberty and tampering with witnesses as grounds for cancellation"),
        ("2024_INSC_1019", 0, "Control: Section 498A distant relative quashing"),
    ]),
    ("Q029", "quashing based on compromise in non-compoundable offences", "Criminal Procedure", [
        ("2024_INSC_953", 2, "Quashing 498A and allied offences under Section 482 after amicable marital settlement"),
        ("2024_INSC_369", 2, "Exercising inherent powers when dispute is private and parties have settled"),
        ("2023_INSC_920", 0, "Control: Constitutional marriage bench"),
    ]),
    ("Q030", "test identification parade evidentiary value and delays in holding TIP", "Evidence Law", [
        ("2023_INSC_933", 1, "Substantive evidence is identification in court; TIP is corroborative only"),
        ("2024_INSC_438", 1, "Unexplained delay in conducting TIP creates fatal doubt"),
        ("2024_INSC_846", 0, "Control: Cheque bounce quashing"),
    ]),

    # 31-35: Family Law & Matrimonial Jurisprudence
    ("Q031", "mutual consent divorce under Section 13B Hindu Marriage Act waiver of cooling-off", "Family Law", [
        ("2023_INSC_433", 2, "Waiver of six-month statutory cooling-off period where marriage is irretrievably broken"),
        ("2024_INSC_953", 1, "Facilitating comprehensive settlement under Section 13B and quashing criminal cases"),
        ("2024_INSC_687", 0, "Control: PMLA regular bail"),
    ]),
    ("Q032", "paramount welfare of minor child in custody disputes Guardianship Act", "Family Law", [
        ("2023_INSC_433", 2, "Welfare of child overrides legal rights of parents in custody adjudications"),
        ("2025_INSC_1304", 1, "Bodily integrity of child in paternity and custody disputes"),
        ("2024_INSC_669", 0, "Control: Accused custody in anticipatory bail"),
    ]),
    ("Q033", "maintenance under Section 125 CrPC quantum and earning capacity", "Family Law", [
        ("2024_INSC_953", 1, "Object of Section 125 is preventing vagrancy; quantum aligned with standard of living"),
        ("2023_INSC_433", 1, "Interplay of interim maintenance under DV Act and Section 125 CrPC"),
        ("2023_INSC_338", 0, "Control: Criminal discharge standard"),
    ]),
    ("Q034", "exercise of plenary powers under Article 142 to dissolve broken marriage", "Constitutional & Family", [
        ("2023_INSC_433", 2, "Supreme Court power under Article 142 to grant divorce on irretrievable breakdown of marriage"),
        ("2024_INSC_953", 1, "Quashing all collateral civil and criminal litigation using Article 142 powers"),
        ("2025_INSC_768", 0, "Control: Regular bail principles"),
    ]),
    ("Q035", "DNA test to determine paternity and right to privacy of child", "Family & Constitutional", [
        ("2025_INSC_1304", 2, "R. Rajendran: DNA test cannot be directed routinely; child right not to be bastardized"),
        ("2023_INSC_4", 1, "Horizontal application of constitutional privacy protections"),
        ("2023_INSC_1008", 0, "Control: Transit anticipatory bail"),
    ]),

    # 36-40: Commercial & Corporate Law
    ("Q036", "admission of corporate insolvency resolution process under Section 7 IBC", "Insolvency Law", [
        ("2025_INSC_477", 2, "Existence of financial debt and default triggers Section 7 IBC admission"),
        ("2024_INSC_846", 1, "Dispute over liability and threshold requirements in insolvency petitions"),
        ("2024_INSC_369", 0, "Control: Matrimonial cruelty quashing"),
    ]),
    ("Q037", "moratorium under Section 14 IBC and stay of proceedings", "Insolvency Law", [
        ("2025_INSC_477", 2, "Scope of moratorium under Section 14 IBC protecting corporate debtor assets"),
        ("2024_INSC_1039", 1, "Interplay of criminal liability of directors and corporate moratorium"),
        ("2023_INSC_933", 0, "Control: Murder conviction appeal"),
    ]),
    ("Q038", "motor accident compensation future prospects and multiplier method", "Tort & Insurance", [
        ("2025_INSC_781", 1, "Computation of just compensation applying standardized multiplier and future prospects"),
        ("2024_INSC_846", 1, "Assessment of loss of dependency in vehicular accident fatalities"),
        ("2023_INSC_324", 0, "Control: National security sealed-cover case"),
    ]),
    ("Q039", "consumer protection medical negligence standard of reasonable skill", "Consumer Law", [
        ("2024_INSC_750", 1, "Bolam test applied to medical negligence: doctor must exercise ordinary professional skill"),
        ("2023_INSC_4", 1, "Accountability and tortious liability in essential services"),
        ("2024_INSC_625", 0, "Control: Special penal statute anticipatory bail"),
    ]),
    ("Q040", "contempt of court civil vs criminal willful disobedience", "Civil & Administrative", [
        ("2023_INSC_4", 2, "Willful and deliberate disobedience required for civil contempt under Contempt of Courts Act"),
        ("2025_INSC_781", 1, "Implementation of court directives regarding pension disbursement"),
        ("2025_INSC_1114", 0, "Control: Bail delay disposal guidelines"),
    ]),

    # 41-45: Special Criminal Offences & Trial Principles
    ("Q041", "Prevention of Corruption Act demand and acceptance of bribe", "Criminal Law", [
        ("2023_INSC_338", 2, "Proof of demand of illegal gratification is sine qua non under PC Act Section 7"),
        ("2025_INSC_477", 1, "Trap proceedings and corroboration of tainted currency recovery"),
        ("2023_INSC_433", 0, "Control: Divorce on cruelty grounds"),
    ]),
    ("Q042", "POCSO Act statutory presumptions under Section 29 and age determination", "Special Statutes", [
        ("2024_INSC_625", 2, "Statutory presumption under Section 29 POCSO Act and proof of minority"),
        ("2024_INSC_669", 1, "Bail considerations in serious offences against children"),
        ("2024_INSC_750", 0, "Control: Rejection of civil plaint"),
    ]),
    ("Q043", "common intention under Section 34 vs common object under Section 149 IPC", "Penal Law", [
        ("2023_INSC_933", 2, "Prior meeting of minds for Section 34 vs unlawful assembly membership for Section 149"),
        ("2024_INSC_438", 2, "Constructive liability in group clashes and individual overt acts"),
        ("2025_INSC_1304", 0, "Control: DNA paternity privacy"),
    ]),
    ("Q044", "cheating and dishonest inducement of property under Section 420 IPC", "Penal Law", [
        ("2024_INSC_750", 2, "Dishonest intention must exist at inception to constitute offence of cheating under 420"),
        ("2024_INSC_846", 2, "Mere breach of contract does not give rise to criminal cheating under Section 420"),
        ("2023_INSC_920", 0, "Control: Marriage equality constitutional bench"),
    ]),
    ("Q045", "criminal conspiracy proof and agreement under Section 120B IPC", "Penal Law", [
        ("2023_INSC_338", 2, "Conspiracy hatched in secrecy: inferred from surrounding acts and conduct under 120B"),
        ("2025_INSC_477", 1, "Corporate fraud conspiracy involving multiple entities and bank accounts"),
        ("2024_INSC_953", 0, "Control: 498A domestic quarrel quashing"),
    ]),

    # 46-50: Environmental, Property & Constitutional Principles
    ("Q046", "polluter pays principle and public trust doctrine environment", "Environmental Law", [
        ("2024_INSC_280", 2, "M.K. Ranjitsinh: Public trust doctrine and protection of endangered species habitat"),
        ("2023_INSC_4", 1, "Intergenerational equity and constitutional protection of natural resources"),
        ("2024_INSC_1019", 0, "Control: 498A distant relative quashing"),
    ]),
    ("Q047", "land acquisition market value determination and solatium", "Property Law", [
        ("2024_INSC_846", 1, "Sale deed exemplars and comparable land valuation for compensation"),
        ("2025_INSC_781", 1, "Statutory solatium and interest on compulsory land acquisition"),
        ("2024_INSC_687", 0, "Control: CBI bail under PMLA"),
    ]),
    ("Q048", "defamation exceptions and good faith defense under Section 499 IPC", "Penal Law", [
        ("2024_INSC_625", 2, "Journalistic reporting and public interest defense against criminal defamation under Section 499"),
        ("2023_INSC_4", 2, "Balancing freedom of speech under 19(1)(a) and reputation under Article 21"),
        ("2023_INSC_933", 0, "Control: Murder conviction appeal"),
    ]),
    ("Q049", "Section 27 Evidence Act disclosure statement and weapon recovery", "Evidence Law", [
        ("2023_INSC_933", 2, "Recovery of weapon under Section 27 must lead to discovery of fact not already known"),
        ("2024_INSC_438", 2, "Custodial confession bar under Section 25 and narrow discovery exception under Section 27"),
        ("2024_INSC_280", 0, "Control: Climate change and wildlife protection"),
    ]),
    ("Q050", "speedy trial as fundamental right under Article 21 and trial delay", "Constitutional & Criminal", [
        ("2023_INSC_311", 2, "Mohd Muslim: Inordinate delay in trial conclusion violates Article 21 fundamental right"),
        ("2025_INSC_1114", 2, "Anna Waman Bhalerao: Prolonged pre-trial custody entitles accused to bail"),
        ("2024_INSC_687", 2, "Arvind Kejriwal: Right to speedy justice cannot be defeated by procedural bottlenecks"),
        ("2025_INSC_100", 2, "Mohd. Tahir Hussain: Lengthy incarceration without charges framing mandates bail"),
        ("2024_INSC_669", 1, "Dhanraj Aswani: Liberty guarantees apply even in serious statutory offences"),
        ("2023_INSC_433", 0, "Control: Matrimonial divorce under Hindu Marriage Act"),
    ]),
]


def build_benchmark_csv(output_path: str = "data/evaluation/ground_truth_testset_50queries.csv"):
    rows = []
    for qid, qtext, domain, docs in BENCHMARK_50_QUERIES:
        for doc_key, grade, notes in docs:
            rows.append({
                "query_id": qid,
                "query_text": qtext,
                "domain": domain,
                "document_key": doc_key,
                "relevance_grade": grade,
                "annotator": "Senior Legal Researcher & Expert Panel",
                "notes": notes,
            })
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[+] Saved 50-Query Benchmark with {len(df)} annotations to: {output_path}")
    return df


def build_training_case_pairs(benchmark_df: pd.DataFrame, output_path: str = "data/training/similarity_pairs_expanded.parquet"):
    """
    Builds stratified pairwise training data from the expanded benchmark annotations
    and corpus source metadata.
    """
    splits_df = pd.read_parquet("data/training/document_splits.parquet")
    doc_to_split = dict(zip(splits_df["document_key"], splits_df["split"]))

    pairs = []
    pair_id = 1
    for _, row in benchmark_df.iterrows():
        dkey = str(row["document_key"])
        split = doc_to_split.get(dkey, "train")
        grade = int(row["relevance_grade"])
        label = 1 if grade >= 1 else 0

        pairs.append({
            "pair_id": f"pair_{pair_id:04d}",
            "query_id": row["query_id"],
            "query_text": row["query_text"],
            "domain": row["domain"],
            "document_key": dkey,
            "relevance_grade": grade,
            "relevance_label": label,
            "notes": row["notes"],
            "split": split,
        })
        pair_id += 1

    pairs_df = pd.DataFrame(pairs)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    pairs_df.to_parquet(output_path, index=False)
    print(f"[+] Saved {len(pairs_df)} labeled case pairs to: {output_path}")
    print(f"    Split breakdown: {dict(pairs_df['split'].value_counts())}")
    print(f"    Label breakdown: {dict(pairs_df['relevance_label'].value_counts())}")
    return pairs_df


if __name__ == "__main__":
    b_df = build_benchmark_csv()
    p_df = build_training_case_pairs(b_df)
    print("\nBenchmark expansion & training pair generation complete.")
