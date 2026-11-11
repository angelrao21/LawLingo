# LawLingo: PDF Path Analysis Report

## Dataset Summary
- **Total Records**: 2,535
- **Valid PDF Paths**: 2,535
- **Missing Paths**: 0
- **Duplicate Paths**: 0

## AWS S3 Path Mapping Structure
The metadata `path` column (e.g. `2023_16_872_887`) maps directly to the public AWS S3 bucket:
`s3://indian-supreme-court-judgments/data/pdf/year=<YEAR>/english/<path>_EN.pdf`
or within the English judgment archive:
`s3://indian-supreme-court-judgments/data/tar/year=<YEAR>/english/english.tar`

## Sample Path Values by Year

### Year 2023
- Case `2023 INSC 1043` (ELDECO HOUSING AND INDUSTRIES LIMITED  v...): `path` = `2023_16_872_887` -> `2023/english/2023_16_872_887_EN.pdf`
- Case `2023 INSC 1047` (RAM LAL versus STATE OF RAJASTHAN & ORS....): `path` = `2023_15_808_820` -> `2023/english/2023_15_808_820_EN.pdf`
- Case `2023 INSC 770` (CENTRAL BUREAU OF INVESTIGATION versus N...): `path` = `2023_14_306_319` -> `2023/english/2023_14_306_319_EN.pdf`

### Year 2024
- Case `2024 INSC 735` (VIJAY SINGH @ VIJAY KR. SHARMA versus TH...): `path` = `2024_10_108_125` -> `2024/english/2024_10_108_125_EN.pdf`
- Case `2024 INSC 199` (MAHANADI COALFIELDS LTD. versus BRAJRAJN...): `path` = `2024_3_627_636` -> `2024/english/2024_3_627_636_EN.pdf`
- Case `2024 INSC 196` (NARESH KUMAR & ANR. versus THE STATE OF ...): `path` = `2024_3_740_746` -> `2024/english/2024_3_740_746_EN.pdf`

### Year 2025
- Case `2025 INSC 24` (KRISHNA DEVI @ SABITRI DEVI (RANI) M/S S...): `path` = `2025_1_81_92` -> `2025/english/2025_1_81_92_EN.pdf`
- Case `2025 INSC 31` (JIT VINAYAK AROLKAR versus STATE OF GOA ...): `path` = `2025_1_230_238` -> `2025/english/2025_1_230_238_EN.pdf`
- Case `2025 INSC 33` (GEETHA V.M. & ORS. versus RETHNASENAN K....): `path` = `2025_1_515_541` -> `2025/english/2025_1_515_541_EN.pdf`
