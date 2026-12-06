---
title: About the PND Care project and its model
source: PND Care model report (this project)
source2: Godswill-Oguzie & Iqbal 2026 – Predictive modelling of postnatal depression and infant bonding outcomes (Sci 8, 172)
---
## What is PND Care?
PND Care is a postnatal depression screening website built as a university major project. It asks you about your family, pregnancy and baby, plus the 10 EPDS questions, and then shows your EPDS score, a PND risk percentage, your overall risk level and next steps. It is a screening aid, not a diagnosis.

## How many questions are there and how long does it take?
The check has 25 questions about your family, support, pregnancy and baby, and the 10 EPDS questions. It takes about 8 minutes.

## What data was the model trained on?
The website model was trained on the Bangladesh postpartum dataset of 800 mothers (Mendeley Data). It uses family, pregnancy, birth and newborn factors. The EPDS and PHQ-9 scores are never used as inputs, so the model cannot simply copy the depression label.

## Why did the project use a new dataset?
The base paper used a Kaggle dataset with 1,503 rows but only 326 unique rows, so many test answers were also in training. Its label, "feeling anxious", is also not a measure of postnatal depression. This project uses a dataset with a real EPDS outcome and removes duplicates before splitting the data.

## Which model does the website use?
Logistic Regression, with probabilities calibrated so that the percentage is a real probability. It was chosen after comparing seven models with repeated 5-fold cross-validation. Random Forest, SVM and XGBoost performed about the same.

## How well does the model perform?
With the 25 questions used on the website, the cross-validated AUC is about 0.83. Using all 46 factors gives 0.84 (95% confidence interval 0.83 to 0.85). This means the model ranks mothers well, but it still makes mistakes, so it should be read as a guide.

## Why was the base paper's 0.99 accuracy not used?
That 0.99 AUC came from duplicate rows that leaked between training and testing, so it reflected memorisation. After removing duplicates the same method gave about 0.79. This project reports honest cross-validated results instead.

## What are the limits of this project?
The model was trained on Bangladeshi mothers and has not yet been validated on Indian mothers. Income bands are in Bangladeshi Taka. The EPDS is a screen, not a diagnosis. Mamata gives general information and is not a counsellor. Always see a doctor for a proper assessment.

## Are my answers private?
Your answers are saved to your account so you can see your history. Only you can see your results when logged in. Keep your password private. This is an academic project, so do not treat it as a medical record.

## Can I take the check again?
Yes. Repeat it every 2 to 4 weeks, or after 2 weeks if your EPDS score was 10 or more. Your history page shows each check and a chart of your EPDS scores over time.

## Who built PND Care and why?
PND Care is a B.Tech project from the Computer Science and Engineering (Networks) department at KITS Warangal. It improves the base paper by Godswill-Oguzie and Iqbal and turns the model into a website for mothers.

## Does PND Care work in other languages?
At present the website is in English. A Telugu or Hindi version is a planned next step.
