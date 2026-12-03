# UofT CSC11 Supervised Learning Course Project (Team: Demi Ogundele and Tilosana Sritharan) - Skin Condition Classification (Eczema, Insect Bite, Folliculitis)

The primary task of this project is to classify skin conditions into one of three categories: Eczema, Insect Bite, and Folliculitis. The input is an RGB image of a skin condition, and the desired output is a categorical classification of what the dominant skin condition is. The data is derived from the Skin Condition Image Network (SCIN) which is an open-sourced dataset that has over 10,000 skin, nail, and hair condition images contributed by people with annotations by dermatologists that have confidence weighted condition scores (Ward et al., 2024). To create a clean, single-label dataset, ambiguous multi-condition cases were withheld, and a minimum confidence threshold of min_confidence = 0.55 was applied to the weighted_skin_condition_label dictionary, leaving us with a pool of 516 cases. From this pool, 336 cases were designated for training, and 180 cases were set aside for testing. Addressing this task is important as medical machine learning models can often have varying levels of performance on different skin tones due to not being properly trained on representative data and darker skin tones. Curating a balanced dataset and analyzing the performance across different skin tones helps combat those issues. 

## Human Baseline 
The human baseline was completed by our team using a dedicated structured evaluation notebook that loaded human_baseline_subset.csv and displayed each case’s primary image path through a structured evaluation spreadsheet. Our team members used medical reference images found online as the basis for assessing each case with a single visualized picture. 

## Symbolic Approach (Algorithmic) 
For the algorithmic component, we developed a computer vision research prototype in Python using OpenCV, scikit-image, and NumPy, aided by structural guidance from Microsoft Copilot Chat and coding assistance from Claude AI. The concepts of edge detection, contours, and shape recognition from lecture 3 were used as the baseline for completing the task. Initially, the algorithm was constructed in a way that converted images to YCbCr to extract the skin color and eliminate background information that is statistically relevant to different skin tones. Then, a list of features was created which includes the redness distribution, blob/circle detection, edge density, contour analysis, texture analysis using Local Binary Patterns (LBP), and Gray-Level Co-occurrence Matrix (GLCM). The result of the calculation was classified into a feature vector with the help of a rule-based engine which is based on the thresholds such as glcm_correlation for Folliculitis and lbp_uniformity for Insect Bite, with Eczema as a fallback. Although the baseline is not medically reliable, it is workable as a research prototype. Thus, this approach properly implements the classification principles required to move forward.  

## Machine Learning Approach 
Our final model architecture uses a Dinov2 image model (dinov2_vitb14) to turn each skin photo into a summary vector and then trains a simple linear layer on top to predict one of three skin conditions, which are Eczema, Insect Bite, or Folliculitis. We chose this setup because DINOv2 already has a strong sense of general visual patterns from lots of images. This feature provides useful image representations even when our dataset is small, compared to other large-scale datasets. Moreover, it provides less risk of overfitting because we only train a small linear layer on top instead of re-training the whole model. This allows the model to be less prone to memorizing noise in the training photos. We also use class weights in the loss function and measure macro recall. This will prevent common conditions from drowning fewer common ones, displaying fairness across unequal class sizes. 

## LLM approach
Ollama with gemma4:e4b was our choice of LLM. The final prompt structure (v0) was:
 <task>
Classify the skin condition present in the image.
</task>
<labels>
Eczema 
Insect Bite 
Folliculitis 
</labels> 
Respond with exactly one label. 

The image is passed in the images field, the schema limits response to one of three labels, and temperature and seed were both 0 so runs can be repeated. Just as the symbolic and ML approaches, the model received one image input, without the case ID. Because our task is straightforward, a single image input and single label output, our prompt was kept short was below Ollama’s context window. We used a 45-case development subset (15 per class) and a 30-case validation set (10 per class), both from our training subset, being disjoint with a fixed seed of 0. 

### LLM Approach Setup
1. pip install -r requirements.txt
2. Install Ollama, then: ollama pull gemma4:e4b
3. cd llmapproach
4. python llm_harness.py            (dev: all prompts)
   python llm_harness.py val v0 v2 v4   (validation)
   python llm_harness.py test v0    (one-time test run, writes ../eval/llm.csv)
5. python llm_inference.py          (sample case, best prompt v0)
Images download automatically into data/images/ (not committed).


## Citations:

Data: SCIN Dataset, Google Research 
https://github.com/google-research-datasets/scin
The SCIN Dataset is licensed with SCIN Data Use License
Modified: Filtered to Eczema, Insect Bite, and Folliculitis cases

SCIN Research Paper Citation:


@article{10.1001/jamanetworkopen.2024.46615,
    author = {Ward, Abbi and Li, Jimmy and Wang, Julie and Lakshminarasimhan, Sriram and Carrick, Ashley and Campana, Bilson and Hartford, Jay and Sreenivasaiah, Pradeep K. and Tiyasirisokchai, Tiya and Virmani, Sunny and Wong, Renee and Matias, Yossi and Corrado, Greg S. and Webster, Dale R. and Smith, Margaret Ann and Siegel, Dawn and Lin, Steven and Ko, Justin and Karthikesalingam, Alan and Semturs, Christopher and Rao, Pooja},
    title = {Creating an Empirical Dermatology Dataset Through Crowdsourcing With Web Search Advertisements},
    journal = {JAMA Network Open},
    volume = {7},
    number = {11},
    pages = {e2446615-e2446615},
    year = {2024},
    month = {11},
    abstract = {Health datasets from clinical sources do not reflect the breadth and diversity of disease, impacting research, medical education, and artificial intelligence tool development. Assessments of novel crowdsourcing methods to create health datasets are needed.To evaluate if web search advertisements (ads) are effective at creating a diverse and representative dermatology image dataset.This prospective observational survey study, conducted from March to November 2023, used Google Search ads to invite internet users in the US to contribute images of dermatology conditions with demographic and symptom information to the Skin Condition Image Network (SCIN) open access dataset. Ads were displayed against dermatology-related search queries on mobile devices, inviting contributions from adults after a digital informed consent process. Contributions were filtered for image safety and measures were taken to protect privacy. Data analysis occurred January to February 2024.Dermatologist condition labels as well as estimated Fitzpatrick Skin Type (eFST) and estimated Monk Skin Tone (eMST) labels.The primary metrics of interest were the number, quality, demographic diversity, and distribution of clinical conditions in the crowdsourced contributions. Spearman rank order correlation was used for all correlation analyses, and the χ2 test was used to analyze differences between SCIN contributor demographics and the US census.In total, 5749 submissions were received, with a median of 22 (14-30) per day. Of these, 5631 (97.9\%) were genuine images of dermatological conditions. Among contributors with self-reported demographic information, female contributors (1732 of 2596 contributors [66.7\%]) and younger contributors (1329 of 2556 contributors [52.0\%] aged \&lt;40 years) had a higher representation in the dataset compared with the US population. Of 2614 contributors who reported race and ethnicity, 852 (32.6\%) reported a racial or ethnic identity other than White. Dermatologist confidence in assigning a differential diagnosis increased with the number of self-reported demographic and skin-condition–related variables (Spearman R = 0.1537; P \&lt; .001). Of 4019 contributions reporting duration since onset, 2170 (54.0\%) reported onset within less than 7 days of submission. Of the 2835 contributions that could be assigned a dermatological differential diagnosis, 2523 (89.0\%) were allergic, infectious, or inflammatory conditions. eFST and eMST distributions reflected the geographical origin of the dataset.The findings of this survey study suggest that search ads are effective at crowdsourcing dermatology images and could therefore be a useful method to create health datasets. The SCIN dataset bridges important gaps in the availability of images of common, short-duration skin conditions.},
    issn = {2574-3805},
    doi = {10.1001/jamanetworkopen.2024.46615},
    url = {https://doi.org/10.1001/jamanetworkopen.2024.46615},
    eprint = {https://jamanetwork.com/journals/jamanetworkopen/articlepdf/2826506/ward\_2024\_oi\_241322\_1731448364.35384.pdf},
}


