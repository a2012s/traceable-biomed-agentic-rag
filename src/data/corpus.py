"""内置生物医学样例语料库。

⚠️ 重要声明（开源诚信）：
本文件中所有 PMID / NCT 编号均为【教学演示用的占位符】，其标题与正文为虚构内容，
与 PubMed / ClinicalTrials.gov 上该编号对应的真实记录【无关】。
禁止将本语料及其生成的回答用于真实临床、科研或决策场景。
生产使用时请把 build_index() 替换为真实数据源（PubMed API / 内部数仓）加载。
详见仓库根目录 DISCLAIMER.md。

四类数据源对应四个专职 agent：
- literature: 期刊文献（PMC/PMID）
- clinical:   临床试验（ClinicalTrials.gov NCT 编号）
- report:     非结构化病理/影像报告
- kg:         知识图谱三元组（UMLS 风格概念关系）

真实项目把 build_index() 换成从 PubMed API / 内部数仓拉取即可，接口不变。
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass
class Document:
    doc_id: str
    source: str
    title: str
    text: str
    url: str
    study_type: str = "narrative"
    evidence_level: str = "4"
    year: int = 2023
    # ---- 父子检索 ----
    # 长文档会被切成若干 chunk 作为检索单元，chunk 的 doc_id 形如 "PMID:x#c0"，
    # parent_id 指回原始文档；短文档不切分，parent_id 为空字符串。
    # 检索用小 chunk（精度），生成用父文档（上下文），见 src/rag/chunking.py。
    parent_id: str = ""
    chunk_index: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


LITERATURE: list[Document] = [
    Document(
        doc_id="PMID:37423117",
        source="literature",
        title="SGLT2 inhibitors and cardiovascular outcomes in type 2 diabetes: a meta-analysis",
        text=("SGLT2 inhibitors significantly reduced major adverse cardiovascular events (MACE) "
              "by 14% (HR 0.86, 95% CI 0.80-0.93) in patients with type 2 diabetes. "
              "Empagliflozin and dapagliflozin showed consistent benefit. "
              "The benefit was independent of glycemic control and was mediated partly by "
              "reduced heart failure hospitalization (HR 0.71)."),
        url="https://pubmed.ncbi.nlm.nih.gov/37423117/",
        study_type="meta-analysis", evidence_level="1", year=2024,
    ),
    Document(
        doc_id="PMID:36100815",
        source="literature",
        title="Osimertinib in EGFR-mutated non-small-cell lung cancer: 5-year follow-up",
        text=("First-line osimertinib achieved a median overall survival of 38.6 months in "
              "EGFR exon 19 deletion or L858R mutant advanced NSCLC. "
              "Brain metastasis incidence was reduced compared with first-generation EGFR-TKI. "
              "Common adverse events included rash and diarrhea; interstitial lung disease occurred in 3.6%."),
        url="https://pubmed.ncbi.nlm.nih.gov/36100815/",
        study_type="randomized-controlled-trial", evidence_level="1", year=2023,
    ),
    Document(
        doc_id="PMID:39201884",
        source="literature",
        title="GLP-1 receptor agonists and renal outcomes: systematic review",
        text=("Pooled analysis of 8 trials (n=62,104) showed GLP-1 receptor agonists reduced "
              "kidney composite outcomes by 18% (HR 0.82, 95% CI 0.75-0.90). "
              "Effect was driven mainly by reduction in albuminuria progression. "
              "Semaglutide showed the most consistent renal signal."),
        url="https://pubmed.ncbi.nlm.nih.gov/39201884/",
        study_type="systematic-review", evidence_level="1", year=2024,
    ),
    Document(
        doc_id="PMID:35581204",
        source="literature",
        title="Mass spectrometry versus immunoassay for serum protein quantification",
        text=("Liquid chromatography-mass spectrometry (LC-MS/MS) offers higher analytical "
              "specificity than immunoassay for low-abundance serum proteins, but requires "
              "specialized infrastructure and trained personnel. "
              "Immunoassay remains first-line in routine clinical laboratories due to throughput."),
        url="https://pubmed.ncbi.nlm.nih.gov/35581204/",
        study_type="review", evidence_level="4", year=2022,
    ),
    Document(
        doc_id="PMID:40218776",
        source="literature",
        title="High-efficacy disease-modifying therapy in early multiple sclerosis: a randomized trial",
        text=("A randomized controlled trial of 892 patients with early relapsing-remitting multiple sclerosis "
              "compared high-efficacy therapy against moderate-efficacy therapy. "
              "The primary endpoint was time to confirmed disability worsening. "
              "High-efficacy therapy reduced disability worsening by 31% (HR 0.69, 95% CI 0.55-0.87). "
              "Adverse events were mainly infusion-related reactions."),
        url="https://pubmed.ncbi.nlm.nih.gov/40218776/",
        study_type="randomized-controlled-trial", evidence_level="1", year=2025,
    ),
    Document(
        doc_id="PMID:38112009",
        source="literature",
        title="Multiple sclerosis diagnosis: 2024 revised McDonald criteria",
        text=("The revised McDonald criteria emphasize MRI evidence of dissemination in space "
              "and time. Cerebrospinal fluid oligoclonal bands can substitute for temporal "
              "dissemination. Early diagnosis is recommended to enable disease-modifying therapy."),
        url="https://pubmed.ncbi.nlm.nih.gov/38112009/",
        study_type="guideline", evidence_level="1", year=2024,
    ),
    Document(
        doc_id="PMID:41001234",
        source="literature",
        title="SGLT2 inhibitors in heart failure with preserved ejection fraction: pooled analysis",
        text=("Background: Heart failure with preserved ejection fraction (HFpEF) accounts for roughly "
              "half of all heart failure cases and has few proven therapies. Methods: We pooled "
              "patient-level data from DAPA-HF and EMPEROR-Preserved, including 9,872 participants "
              "with ejection fraction above 40 percent, followed for a median of 26 months. The primary "
              "composite endpoint was cardiovascular death or hospitalization for heart failure. "
              "Results: SGLT2 inhibition reduced the primary composite endpoint by 23 percent "
              "(HR 0.77, 95% CI 0.69-0.86), with consistent benefit across ejection fraction strata "
              "from 41 to 65 percent. Hospitalization for heart failure alone fell by 30 percent "
              "(HR 0.70). The effect on cardiovascular death was not statistically significant "
              "(HR 0.91, 95% CI 0.79-1.05). Kidney function declined more slowly in the treatment arm, "
              "with an eGFR slope difference of 1.4 mL/min/1.73m2 per year. Genital mycotic infections "
              "were more frequent (6.7 percent versus 1.8 percent); ketoacidosis remained rare. "
              "Limitations: trial populations under-represented patients with severe obesity and those "
              "with eGFR below 20."),
        url="https://pubmed.ncbi.nlm.nih.gov/41001234/",
        study_type="meta-analysis", evidence_level="1", year=2025,
    ),
    Document(
        doc_id="PMID:41002345",
        source="literature",
        title="Semaglutide and cardiovascular outcomes in obesity without diabetes",
        text=("Background: Whether semaglutide reduces cardiovascular events in people with established "
              "cardiovascular disease and overweight or obesity, but without diabetes, was unknown. "
              "Methods: Multicentre, double-blind trial randomizing 17,604 adults with BMI 27 or higher "
              "and prior myocardial infarction, stroke, or peripheral arterial disease to weekly "
              "semaglutide 2.4 mg or placebo. The primary endpoint was a composite of cardiovascular "
              "death, nonfatal myocardial infarction, or nonfatal stroke. Results: Over a mean "
              "follow-up of 39.8 months the primary endpoint occurred in 6.5 percent of the semaglutide "
              "group versus 8.0 percent of placebo (HR 0.80, 95% CI 0.72-0.90). Weight loss averaged "
              "9.4 percent at 104 weeks. Gastrointestinal adverse events leading to discontinuation "
              "occurred in 10.0 percent versus 6.4 percent. There was no significant increase in "
              "pancreatitis or medullary thyroid carcinoma. Limitations: the trial enrolled "
              "predominantly White participants and excluded people with eGFR below 30; kidney outcomes "
              "were exploratory."),
        url="https://pubmed.ncbi.nlm.nih.gov/41002345/",
        study_type="randomized-controlled-trial", evidence_level="1", year=2025,
    ),
    Document(
        doc_id="PMID:41003456",
        source="literature",
        title="Mechanisms of acquired resistance to osimertinib in EGFR-mutant NSCLC",
        text=("Background: Acquired resistance to first-line osimertinib limits long-term benefit in "
              "EGFR-mutant non-small-cell lung cancer. Methods: We prospectively collected plasma and "
              "tissue at progression from 312 patients treated with first-line osimertinib. Resistance "
              "mechanisms were assigned by next-generation sequencing of cell-free DNA, with tissue "
              "confirmation where feasible. Results: MET amplification was the most common bypass "
              "mechanism, detected in 22 percent of patients, followed by EGFR C797S in 14 percent and "
              "small-cell transformation in 6 percent. Fifteen percent of patients had no identifiable "
              "mechanism. Median time to progression was 19.1 months overall, and 14.3 months in "
              "patients with MET amplification. In an exploratory analysis, patients with MET "
              "amplification who received a MET tyrosine kinase inhibitor after progression had longer "
              "post-progression survival than those who received chemotherapy alone. Limitations: "
              "plasma genotyping misses some tissue-only mechanisms, and post-progression treatment "
              "was not randomized."),
        url="https://pubmed.ncbi.nlm.nih.gov/41003456/",
        study_type="cohort", evidence_level="2", year=2025,
    ),
    Document(
        doc_id="PMID:41004567",
        source="literature",
        title="Serum neurofilament light chain as a response biomarker in relapsing multiple sclerosis",
        text=("Background: Serum neurofilament light chain (sNfL) reflects axonal injury and may serve "
              "as an early marker of treatment response in multiple sclerosis. Methods: We analysed "
              "stored serum from 1,204 participants in two phase 3 trials of disease-modifying therapy, "
              "with annual sampling and annualized relapse rate as the clinical reference standard. "
              "Results: Baseline sNfL was elevated in 61 percent of participants relative to "
              "age-matched controls. A 30 percent reduction in sNfL at 12 months was associated with a "
              "lower subsequent annualized relapse rate (rate ratio 0.71, 95% CI 0.58-0.87) and fewer "
              "new T2 lesions on MRI. The association persisted after adjustment for age, baseline "
              "lesion count, and treatment arm. sNfL changes preceded confirmed disability worsening by "
              "a median of 9 months. Limitations: sNfL is not disease-specific, rises with renal "
              "impairment and high BMI, and assay platforms are not yet standardized across "
              "laboratories."),
        url="https://pubmed.ncbi.nlm.nih.gov/41004567/",
        study_type="cohort", evidence_level="2", year=2025,
    ),
    Document(
        doc_id="PMID:41005678",
        source="literature",
        title="Validation of an LC-MS/MS assay for therapeutic drug monitoring of monoclonal antibodies",
        text=("Background: Immunoassays for monoclonal antibody concentrations suffer from "
              "cross-reactivity with soluble targets and anti-drug antibodies. Methods: We developed a "
              "bottom-up LC-MS/MS workflow using a signature peptide after trypsin digestion, with a "
              "stable isotope-labelled internal standard, and validated it according to ICH M10 over "
              "20 analytical runs. Results: The assay was linear from 2 to 500 micrograms per "
              "millilitre with a coefficient of determination above 0.99. Intra-run and inter-run "
              "imprecision were below 8 and 11 percent respectively. Recovery ranged from 92 to 106 "
              "percent. In 148 clinical samples, LC-MS/MS agreed with a target-specific ELISA within 15 "
              "percent for 131 samples; discordant samples were enriched for high soluble target "
              "concentrations. Throughput was 96 samples per batch with a 6-hour turnaround, compared "
              "with 3 hours for ELISA. Limitations: sample preparation is labour-intensive, requires a "
              "signature peptide unique to each antibody, and is not suitable for STAT requests."),
        url="https://pubmed.ncbi.nlm.nih.gov/41005678/",
        study_type="validation-study", evidence_level="2", year=2025,
    ),
    Document(
        doc_id="PMID:41006789",
        source="literature",
        title="2025 clinical practice guideline: diagnosis and management of heart failure with preserved ejection fraction",
        text=("Scope and definitions. This guideline addresses adults with heart failure and left "
              "ventricular ejection fraction of 50 percent or greater. HFpEF is defined by symptoms "
              "and signs of congestion, preserved ejection fraction, and objective evidence of "
              "elevated left ventricular filling pressures at rest or during exercise. Patients with "
              "ejection fraction between 41 and 49 percent are classified as mildly reduced and are "
              "covered by a separate document. "
              "Diagnosis. A confirmed diagnosis requires three elements: typical symptoms, elevated "
              "natriuretic peptides, and structural or functional evidence of raised filling "
              "pressures on echocardiography or invasive testing. The H2FPEF score may be used to "
              "estimate probability when natriuretic peptides are indeterminate. Exercise stress "
              "echocardiography is recommended when resting studies are inconclusive. "
              "Pharmacotherapy. Recommendation 1: SGLT2 inhibitors are recommended for all patients "
              "with HFpEF to reduce the risk of heart failure hospitalization and cardiovascular "
              "death, irrespective of diabetes status (Class 1, Level A). Recommendation 2: GLP-1 "
              "receptor agonists may be considered in patients with HFpEF and body mass index of 30 "
              "or greater to improve symptoms and functional capacity (Class 2b, Level B). "
              "Recommendation 3: loop diuretics are recommended for relief of congestion, titrated "
              "to euvolemia; routine use in the absence of congestion is discouraged (Class 1, "
              "Level C). Recommendation 4: angiotensin receptor-neprilysin inhibitors and "
              "angiotensin receptor blockers are not recommended for HFpEF on the basis of current "
              "randomized evidence (Class 3, Level A). Recommendation 5: beta-blockers should not be "
              "started solely for the indication of HFpEF, but should be continued when prescribed "
              "for another indication such as atrial fibrillation or coronary disease. "
              "Comorbidity management. In patients with chronic kidney disease, SGLT2 inhibitors "
              "should be continued until dialysis or transplantation, with an expected initial dip "
              "in estimated glomerular filtration rate of up to 30 percent that does not require "
              "discontinuation. In patients with obesity, a structured weight management programme "
              "is recommended, and GLP-1 receptor agonists are preferred when pharmacotherapy is "
              "indicated. In atrial fibrillation, rate control and anticoagulation follow "
              "condition-specific guidance; rhythm control does not substitute for heart failure "
              "therapy. "
              "Monitoring. Natriuretic peptides should be measured at baseline and every six months. "
              "Estimated glomerular filtration rate and potassium should be checked at baseline, "
              "within two weeks of initiating or up-titrating therapy, and every three months "
              "thereafter. Symptoms and functional class should be reassessed at each visit. "
              "Special populations. In adults over 80 years or with frailty, start at half the usual "
              "dose and prioritize symptom relief over prognostic therapy. In pregnancy, SGLT2 "
              "inhibitors must be discontinued before conception. "
              "Evidence gaps. Randomized evidence in patients with ejection fraction above 65 "
              "percent, in those with severe obesity, and in those with estimated glomerular "
              "filtration rate below 20 remains limited."),
        url="https://pubmed.ncbi.nlm.nih.gov/41006789/",
        study_type="guideline", evidence_level="1", year=2025,
    ),
    Document(
        doc_id="PMID:41007890",
        source="literature",
        title="Consensus statement: diagnosis and monitoring of multiple sclerosis in adults",
        text=("Scope. This consensus statement covers the diagnostic pathway and monitoring of adults "
              "with suspected or confirmed multiple sclerosis, excluding paediatric-onset disease and "
              "neuromyelitis optica spectrum disorders. "
              "Clinical presentation. Typical presentations include unilateral optic neuritis, "
              "partial myelopathy, brainstem syndromes, and sensory disturbance lasting more than 24 "
              "hours. A first event is classified as a clinically isolated syndrome until "
              "dissemination in space and time is established. "
              "MRI protocol. A baseline brain and spinal cord MRI should be obtained with and without "
              "gadolinium, including sagittal FLAIR and axial T2 sequences with slice thickness of 3 "
              "mm or less. Follow-up brain MRI is recommended at 12 months after initiation of "
              "disease-modifying therapy, then annually for the first three years, and thereafter "
              "every two years if clinically stable. Earlier imaging is indicated after any new "
              "clinical relapse or unexplained worsening. "
              "Cerebrospinal fluid. Lumbar puncture is not required for diagnosis when clinical and "
              "MRI criteria are met, but is recommended when the presentation is atypical, when "
              "imaging is equivocal, or when an alternative diagnosis is plausible. The presence of "
              "two or more cerebrospinal fluid-specific oligoclonal bands supports dissemination in "
              "time and may substitute for a new T2 lesion on follow-up imaging. "
              "Applying diagnostic criteria. Dissemination in space requires lesions in at least two "
              "of four regions: periventricular, cortical or juxtacortical, infratentorial, and "
              "spinal cord. Dissemination in time requires a new T2 or enhancing lesion on follow-up "
              "imaging, or simultaneous presence of enhancing and non-enhancing lesions, or "
              "cerebrospinal fluid-specific oligoclonal bands. "
              "Monitoring treatment response. Annualized relapse rate, confirmed disability "
              "progression at three and six months, and new or enlarging T2 lesions are the core "
              "measures. Serum neurofilament light chain may be used as a supplementary marker, with "
              "the caveat that it is not disease-specific and rises with renal impairment, high body "
              "mass index, and recent physical trauma. "
              "Pregnancy. Disease-modifying therapy should be planned before conception. Injectable "
              "platform therapies may be continued; fingolimod, teriflunomide, and S1P receptor "
              "modulators should be stopped with an appropriate washout. Postpartum relapse risk is "
              "elevated in the first three months and should be anticipated. "
              "Evidence gaps. The optimal interval for surveillance imaging beyond five years, the "
              "role of brain volume measurement in routine care, and treatment strategies for "
              "progressive phenotypes remain uncertain."),
        url="https://pubmed.ncbi.nlm.nih.gov/41007890/",
        study_type="guideline", evidence_level="1", year=2025,
    ),
]

CLINICAL: list[Document] = [
    Document(
        doc_id="NCT04925583",
        source="clinical",
        title="Phase 3 trial of dapagliflozin in CKD with type 2 diabetes",
        text=("Enrollment 11,404. Intervention dapagliflozin 10mg daily versus placebo. "
              "Primary outcome: composite of sustained eGFR decline, ESKD, or renal/cardiovascular death. "
              "Status: completed. Result: primary endpoint met with 39% relative risk reduction. "
              "Sponsor: AstraZeneca."),
        url="https://clinicaltrials.gov/study/NCT04925583",
        study_type="phase-3-trial", evidence_level="1", year=2023,
    ),
    Document(
        doc_id="NCT05123410",
        source="clinical",
        title="Osimertinib plus chemotherapy in advanced EGFR-mutated NSCLC",
        text=("Phase 3, n=557. Combination improved progression-free survival to 18.9 months "
              "versus 10.2 months with osimertinib alone. Status: active, not recruiting. "
              "Grade 3+ adverse events 42% vs 19%."),
        url="https://clinicaltrials.gov/study/NCT05123410",
        study_type="phase-3-trial", evidence_level="1", year=2024,
    ),
    Document(
        doc_id="NCT03877144",
        source="clinical",
        title="Semaglutide 2.4mg in obesity-related kidney disease",
        text=("Phase 2 proof-of-concept, n=296. Exploratory endpoint of albuminuria reduction. "
              "Status: recruiting. Estimated completion 2026. No efficacy results posted yet."),
        url="https://clinicaltrials.gov/study/NCT03877144",
        study_type="phase-2-trial", evidence_level="2", year=2025,
    ),
    Document(
        doc_id="NCT06112233",
        source="clinical",
        title="Phase 3 trial of semaglutide in HFpEF with obesity",
        text=("Phase 3, randomized, double-blind, placebo-controlled. Enrollment target 1,200 adults "
              "with heart failure with preserved ejection fraction, BMI 30 or higher, and elevated "
              "natriuretic peptides. Intervention: semaglutide 2.4 mg subcutaneously once weekly versus "
              "placebo, added to usual care. Primary endpoints: change in Kansas City Cardiomyopathy "
              "Questionnaire clinical summary score and change in body weight at 52 weeks. Key "
              "secondary endpoints: six-minute walk distance, high-sensitivity C-reactive protein, and "
              "a composite of cardiovascular death or heart failure events. Status: active, not "
              "recruiting. Estimated primary completion 2027. No efficacy results posted yet."),
        url="https://clinicaltrials.gov/study/NCT06112233",
        study_type="phase-3-trial", evidence_level="1", year=2025,
    ),
    Document(
        doc_id="NCT06223344",
        source="clinical",
        title="Phase 2 trial of a MET inhibitor plus osimertinib in EGFR-mutant NSCLC with MET amplification",
        text=("Phase 2, single-arm, open-label. Enrollment 84 adults with advanced EGFR-mutant "
              "non-small-cell lung cancer and MET amplification detected in plasma or tissue after "
              "progression on first-line osimertinib. Intervention: savolitinib 600 mg daily plus "
              "continued osimertinib 80 mg daily. Primary endpoint: objective response rate by blinded "
              "independent review. Secondary endpoints: progression-free survival, duration of response, "
              "and safety. Status: recruiting. Estimated completion 2028. The early safety run-in "
              "reported grade 3 or higher adverse events in 38 percent of participants, most commonly "
              "peripheral edema and elevated liver enzymes."),
        url="https://clinicaltrials.gov/study/NCT06223344",
        study_type="phase-2-trial", evidence_level="2", year=2025,
    ),
]

REPORTS: list[Document] = [
    Document(
        doc_id="RPT-2024-0912",
        source="report",
        title="Pathology report: lung adenocarcinoma resection",
        text=("Specimen: left upper lobectomy. Histology: invasive adenocarcinoma, acinar predominant. "
              "Tumor size 3.2 cm. Margins negative. Lymph nodes: 0/14 positive. "
              "Molecular: EGFR exon 19 deletion detected by NGS (allele frequency 18.4%). "
              "PD-L1 TPS 15%."),
        url="internal://pathology/RPT-2024-0912",
        study_type="case-report", evidence_level="3", year=2024,
    ),
    Document(
        doc_id="RPT-2024-1130",
        source="report",
        title="Radiology report: brain MRI, demyelination workup",
        text=("Multiple periventricular and juxtacortical T2 hyperintensities, some enhancing "
              "after gadolinium. No mass effect. Findings are consistent with demyelinating "
              "disease; correlate with CSF oligoclonal bands and clinical history."),
        url="internal://radiology/RPT-2024-1130",
        study_type="case-report", evidence_level="3", year=2024,
    ),
    Document(
        doc_id="RPT-2025-0201",
        source="report",
        title="Pathology report: renal biopsy, diabetic nephropathy",
        text=("Specimen: ultrasound-guided core biopsy of the left kidney, two cores, 14 glomeruli. "
              "Light microscopy: diffuse mesangial expansion with nodular glomerulosclerosis "
              "(Kimmelstiel-Wilson lesions), mild interstitial fibrosis and tubular atrophy involving "
              "20 percent of sampled cortex. Arteriolar hyalinosis present. Immunofluorescence: linear "
              "IgG along glomerular and tubular basement membranes, no significant IgA, IgM, C3, or C1q "
              "deposition. Electron microscopy: thickened glomerular basement membrane measuring 480 "
              "nm, podocyte foot process effacement involving 40 percent. Findings are consistent with "
              "diabetic nephropathy, class III. No evidence of crescent formation or vasculitis. "
              "Recommendation: correlate with HbA1c, urine albumin-to-creatinine ratio, and eGFR trend."),
        url="internal://pathology/RPT-2025-0201",
        study_type="case-report", evidence_level="3", year=2025,
    ),
    Document(
        doc_id="RPT-2025-0202",
        source="report",
        title="Radiology report: brain MRI follow-up, multiple sclerosis",
        text=("Comparison: prior MRI 14 months ago. Technique: 3T brain MRI with and without "
              "gadolinium. Findings: two new ovoid T2 hyperintense lesions in the right frontal "
              "periventricular white matter and left juxtacortical region, both demonstrating "
              "incomplete ring enhancement after gadolinium. Existing lesions remain stable in size. "
              "No new infratentorial or spinal cord lesions. No mass effect or midline shift. Brain "
              "volume assessment shows a 0.6 percent decrease in whole-brain volume compared with the "
              "prior study, within measurement error. Impression: new enhancing lesions consistent "
              "with active demyelinating disease, meeting dissemination in time. Recommend correlation "
              "with clinical relapse history and consideration of treatment escalation."),
        url="internal://radiology/RPT-2025-0202",
        study_type="case-report", evidence_level="3", year=2025,
    ),
]

KG_TRIPLES: list[Document] = [
    Document(
        doc_id="UMLS:C0011860",
        source="kg",
        title="Diabetes Mellitus, Type 2",
        text=("UMLS:C0011860 Type 2 diabetes mellitus --has_complication--> diabetic kidney disease; "
              "--treated_by--> SGLT2 inhibitors; --treated_by--> GLP-1 receptor agonists; "
              "--has_risk_factor--> obesity."),
        url="https://uts.nlm.nih.gov/", study_type="knowledge-graph", evidence_level="4", year=2025,
    ),
    Document(
        doc_id="UMLS:C0026769",
        source="kg",
        title="Multiple Sclerosis",
        text=("UMLS:C0026769 Multiple sclerosis --diagnosed_by--> McDonald criteria; "
              "--has_finding--> oligoclonal bands; --treated_by--> disease-modifying therapy."),
        url="https://uts.nlm.nih.gov/", study_type="knowledge-graph", evidence_level="4", year=2025,
    ),
    Document(
        doc_id="UMLS:C0006825",
        source="kg",
        title="EGFR gene",
        text=("UMLS:C0006825 EGFR --mutation--> exon 19 deletion; --mutation--> L858R; "
              "--targeted_by--> osimertinib; --associated_with--> non-small-cell lung carcinoma."),
        url="https://uts.nlm.nih.gov/", study_type="knowledge-graph", evidence_level="4", year=2025,
    ),
    Document(
        doc_id="UMLS:C0027506",
        source="kg",
        title="Mass Spectrometry",
        text=("UMLS:C0027506 Mass spectrometry --is_a--> analytical chemistry method; "
              "--used_for--> serum protein quantification; --compared_with--> immunoassay."),
        url="https://uts.nlm.nih.gov/", study_type="knowledge-graph", evidence_level="4", year=2025,
    ),
    Document(
        doc_id="UMLS:C0020443",
        source="kg",
        title="Heart Failure",
        text=("UMLS:C0020443 Heart failure --has_subtype--> heart failure with preserved ejection "
              "fraction; --has_subtype--> heart failure with reduced ejection fraction; "
              "--treated_by--> SGLT2 inhibitors; --treated_by--> diuretics; "
              "--has_finding--> elevated natriuretic peptides; --assessed_by--> ejection fraction."),
        url="https://uts.nlm.nih.gov/", study_type="knowledge-graph", evidence_level="4", year=2025,
    ),
]

ALL_DOCUMENTS = LITERATURE + CLINICAL + REPORTS + KG_TRIPLES

# 缩写消歧词典：医学查询没做这一步，检索必然跑偏（JD 明确要求 Query Rewriting）
ABBREVIATIONS = {
    "ms": {"multiple sclerosis": "多发性硬化", "mass spectrometry": "质谱分析"},
    "egfr": {"epidermal growth factor receptor": "表皮生长因子受体"},
    "nsclc": {"non-small-cell lung cancer": "非小细胞肺癌"},
    "t2dm": {"type 2 diabetes mellitus": "2型糖尿病"},
    "mace": {"major adverse cardiovascular events": "主要不良心血管事件"},
    "ckd": {"chronic kidney disease": "慢性肾脏病"},
    "dmp": {"disease-modifying therapy": "疾病修饰治疗"},
}

# 多义缩写的语境线索：用于从候选义项里选出与提问语境相符的那一个。
# 只做"扩展全部义项"会把两个义项的文献一起召回 —— 问诊断标准却引用了质谱方法学论文。
ABBREVIATION_SENSE_CUES: dict[str, dict[str, tuple[str, ...]]] = {
    "ms": {
        "multiple sclerosis": (
            "诊断", "标准", "复发", "缓解", "残疾", "脱髓鞘", "影像", "治疗",
            "mcdonald", "oligoclonal", "demyelination", "relapsing", "disability", "mri",
        ),
        "mass spectrometry": (
            "质谱", "定量", "检测", "蛋白", "通量", "色谱",
            "spectrometry", "quantification", "analytical", "chromatography", "lc-ms", "immunoassay",
        ),
    },
}


def resolve_senses(question: str) -> dict[str, list[str]]:
    """按语境线索选出每个多义缩写应采用义项。

    无任何线索命中时返回全部义项（宁可多召回，也不猜错方向）。
    """
    lowered = question.lower()
    resolved: dict[str, list[str]] = {}
    for abbr, senses in ABBREVIATION_SENSE_CUES.items():
        if not re.search(rf"(?<![a-z0-9]){re.escape(abbr)}(?![a-z0-9])", lowered):
            continue
        scored = {
            sense: sum(1 for cue in cues if cue in lowered)
            for sense, cues in senses.items()
        }
        best = max(scored, key=lambda k: scored[k])
        resolved[abbr] = [best] if scored[best] > 0 else list(senses)
    return resolved

# 领域关键词 -> 应分派的专家，作为 Mock 编排器的路由规则
DOMAIN_HINTS = {
    "diabetes": ["diabetes", "血糖", "糖", "sglt2", "glp-1", "dapagliflozin", "semaglutide", "糖尿病"],
    "lung": ["egfr", "nsclc", "lung", "osimertinib", "肺", "腺癌", "奥希替尼"],
    "ms": ["multiple sclerosis", "脱髓鞘", "oligoclonal", "mcdonald", "多发性硬化"],
}


def build_index() -> list[Document]:
    """生产环境替换为真实数据源加载；保持返回 Document 列表即可。"""
    return list(ALL_DOCUMENTS)
