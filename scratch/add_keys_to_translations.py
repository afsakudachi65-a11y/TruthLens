"""
Script to add complementary UI translation keys to translations.py across all 4 languages.
"""

import sys

NEW_KEYS = {
    # Homepage additions
    "sidebar_source_lang_help": {
        "en": "Select input language or Auto Detect. Non-English news (Hindi, Kannada, Marathi) will be translated into English before classification.",
        "hi": "इनपुट भाषा चुनें या स्वतः पहचान (Auto Detect) करें। गैर-अंग्रेजी समाचार (हिन्दी, कन्नड़, मराठी) का वर्गीकरण से पूर्व अंग्रेजी में अनुवाद किया जाएगा।",
        "kn": "ಇನ್‌ಪುಟ್ ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ ಅಥವಾ ಸ್ವಯಂ ಪತ್ತೆ (Auto Detect) ಮಾಡಿ. ಇಂಗ್ಲಿಷೇತರ ಸುದ್ದಿಗಳನ್ನು (ಹಿಂದಿ, ಕನ್ನಡ, ಮರಾಠಿ) ವರ್ಗೀಕರಣಕ್ಕೆ ಮುನ್ನ ಇಂಗ್ಲಿಷ್‌ಗೆ ಅನುವಾದಿಸಲಾಗುತ್ತದೆ.",
        "mr": "इनपुट भाषा निवडा किंवा स्वयं ओळख (Auto Detect) करा. गैर-इंग्रजी बातम्या (हिंदी, कन्नड, मराठी) वर्गीकरणापूर्वी इंग्रजीत भाषांतरित केल्या जातील.",
    },
    "model_best_auto": {
        "en": "Best Model (Auto-selected)",
        "hi": "सर्वश्रेष्ठ मॉडल (स्वतः-चयनित)",
        "kn": "ಅತ್ಯುತ್ತಮ ಮಾದರಿ (ಸ್ವಯಂ-ಆಯ್ಕೆಮಾಡಲಾಗಿದೆ)",
        "mr": "सर्वोत्कृष्ट मॉडेल (स्वयं-निवडलेले)",
    },
    "model_lr": {
        "en": "Logistic Regression",
        "hi": "लॉजिस्टिक रिग्रेशन (Logistic Regression)",
        "kn": "ಲಾಜಿಸ್ಟಿಕ್ ರಿಗ್ರೆಷನ್ (Logistic Regression)",
        "mr": "लॉजिस्टीक रिग्रेशन (Logistic Regression)",
    },
    "model_mnb": {
        "en": "Multinomial Naive Bayes",
        "hi": "मल्टीनोमियल नाइव बेयस (Multinomial Naive Bayes)",
        "kn": "ಮಲ್ಟಿನೋಮಿಯಲ್ ನೈವ್ ಬೇಯೆಸ್ (Multinomial Naive Bayes)",
        "mr": "मल्टिनोमियल नाइव्ह बेयस (Multinomial Naive Bayes)",
    },
    "model_svm": {
        "en": "Linear SVM",
        "hi": "लीनियर एसवीएम (Linear SVM)",
        "kn": "ಲೀನಿಯರ್ ಎಸ್‌ವಿಎಂ (Linear SVM)",
        "mr": "लिनियर एसव्हीएम (Linear SVM)",
    },
    "lime_words_fake": {
        "en": "Words influencing Fake",
        "hi": "फर्जी (Fake) की ओर प्रभावित करने वाले शब्द",
        "kn": "ನಕಲಿ (Fake) ಕಡೆಗೆ ಪ್ರಭಾವ ಬೀರುವ ಪದಗಳು",
        "mr": "खोट्या (Fake) बातमीकडे झुकवणारे शब्द",
    },
    "lime_words_real": {
        "en": "Words influencing Real",
        "hi": "सच्चे (Real) की ओर प्रभावित करने वाले शब्द",
        "kn": "ನೈಜ (Real) ಕಡೆಗೆ ಪ್ರಭಾವ ಬೀರುವ ಪದಗಳು",
        "mr": "खऱ्या (Real) बातमीकडे झुकवणारे शब्द",
    },
    "lime_none_detected": {
        "en": "None detected among top features.",
        "hi": "शीर्ष विशेषताओं में से कोई नहीं मिला।",
        "kn": "ಪ್ರಮುಖ ವೈಶಿಷ್ಟ್ಯಗಳಲ್ಲಿ ಯಾವುದೂ ಕಂಡುಬಂದಿಲ್ಲ.",
        "mr": "प्रमुख वैशिष्ट्यांमध्ये काहीही आढळले नाही.",
    },
    "lime_chart_header": {
        "en": "Feature Contribution Chart",
        "hi": "विशेषता योगदान चार्ट",
        "kn": "ವೈಶಿಷ್ಟ್ಯ ಕೊಡುಗೆ ಚಾರ್ಟ್",
        "mr": "वैशिष्ट्य योगदान तक्ता",
    },
    "lime_chart_title": {
        "en": "Local Word Influences (Red = Fake, Green = Real)",
        "hi": "स्थानीय शब्द प्रभाव (लाल = फर्जी, हरा = सच्चा)",
        "kn": "ಸ್ಥಳೀಯ ಪದ ಪ್ರಭಾವಗಳು (ಕೆಂಪು = ನಕಲಿ, ಹಸಿರು = ನೈಜ)",
        "mr": "स्थानिक शब्द प्रभाव (लाल = खोटे, हिरवा = खरे)",
    },
    "lime_chart_xlabel": {
        "en": "Contribution to {label} prediction (LIME weight)",
        "hi": "{label} भविष्यवाणी में योगदान (LIME भार)",
        "kn": "{label} ಮುನ್ಸೂಚನೆಗೆ ಕೊಡುಗೆ (LIME ತೂಕ)",
        "mr": "{label} भाकितातील योगदान (LIME वजन)",
    },
    "lime_chart_ylabel": {
        "en": "Word / Feature",
        "hi": "शब्द / विशेषता",
        "kn": "ಪದ / ವೈಶಿಷ್ಟ್ಯ",
        "mr": "शब्द / वैशिष्ट्य",
    },
    "lime_legend_supports_fake": {
        "en": "Supports Fake",
        "hi": "फर्जी (Fake) का समर्थन करता है",
        "kn": "ನಕಲಿ (Fake) ಯನ್ನು ಬೆಂಬಲಿಸುತ್ತದೆ",
        "mr": "खोट्या (Fake) ला समर्थन देतो",
    },
    "lime_legend_supports_real": {
        "en": "Supports Real",
        "hi": "सच्चे (Real) का समर्थन करता है",
        "kn": "ನೈಜ (Real) ಯನ್ನು ಬೆಂಬಲಿಸುತ್ತದೆ",
        "mr": "खऱ्या (Real) ला समर्थन देतो",
    },
    "lime_view_highlighted_header": {
        "en": "📰 View highlighted article text",
        "hi": "📰 हाइलाइट किया गया समाचार पाठ देखें",
        "kn": "📰 ಹೈಲೈಟ್ ಮಾಡಲಾದ ಲೇಖನ ಪಠ್ಯವನ್ನು ವೀಕ್ಷಿಸಿ",
        "mr": "📰 हायलाइट केलेला बातमी मजकूर पहा",
    },
    "lime_view_highlighted_caption": {
        "en": "This is the exact text submitted for the prediction above. Highlights show local word contributions, not a fact check.",
        "hi": "यह उपर्युक्त भविष्यवाणी के लिए प्रस्तुत सटीक पाठ है। हाइलाइट्स केवल स्थानीय शब्द योगदान दर्शाते हैं, तथ्यात्मक जांच नहीं।",
        "kn": "ಇದು ಮೇಲಿನ ಮುನ್ಸೂಚನೆಗಾಗಿ ಸಲ್ಲಿಸಲಾದ ನಿಖರವಾದ ಪಠ್ಯವಾಗಿದೆ. ಹೈಲೈಟ್‌ಗಳು ಸ್ಥಳೀಯ ಪದಗಳ ಕೊಡುಗೆಯನ್ನು ತೋರಿಸುತ್ತವೆ, ಸತ್ಯ ಪರಿಶೀಲನೆಯನ್ನಲ್ಲ.",
        "mr": "हे वरील भाकितासाठी सादर केलेला मूळ मजकूर आहे. हायलाइट्स केवळ स्थानिक शब्दांचे योगदान दर्शवतात, तथ्य तपासणी नव्हे.",
    },
    "lime_label_article_analysed": {
        "en": "Article analysed",
        "hi": "विश्लेषण किया गया समाचार",
        "kn": "ವಿಶ್ಲೇಷಿಸಲಾದ ಲೇಖನ",
        "mr": "विश्लेषण केलेली बातमी",
    },
    "lime_how_to_body": {
        "en": (
            "- **Why LIME?** LIME (Local Interpretable Model-agnostic Explanations) creates "
            "variations of the submitted article to observe how the model's confidence shifts, "
            "identifying which individual words most influenced the final prediction.\\n"
            "- **Word Contributions:** Red words pulled the model toward predicting Fake; "
            "green words pulled the model toward predicting Real.\\n"
            "- **LIME Weight:** A larger absolute weight indicates a stronger influence on this specific prediction.\\n"
            "- **Important Note:** Word attributions describe statistical patterns learned by the model—they do not verify factual accuracy."
        ),
        "hi": (
            "- **LIME क्यों?** LIME (लोकल इंटरप्रिटेबल मॉडल-एग्नॉस्टिक एक्सप्लेनेशन्स) प्रस्तुत लेख के रूपांतर तैयार करके यह देखता है कि मॉडल का विश्वास कैसे बदलता है, जिससे यह पता चलता है कि किन विशिष्ट शब्दों ने अंतिम भविष्यवाणी को सबसे अधिक प्रभावित किया।\\n"
            "- **शब्द योगदान:** लाल शब्द मॉडल को फर्जी (Fake) भविष्यवाणी की ओर खींचते हैं; हरे शब्द मॉडल को सच्चे (Real) की ओर खींचते हैं।\\n"
            "- **LIME भार:** अधिक पूर्ण मान (Absolute Weight) इस विशिष्ट भविष्यवाणी पर अधिक मजबूत प्रभाव दर्शाता है।\\n"
            "- **महत्वपूर्ण टिप्पणी:** शब्द विशेषताएँ केवल मॉडल द्वारा सीखे गए सांख्यिकीय पैटर्न का वर्णन करती हैं—ये तथ्यात्मक सटीकता की पुष्टि नहीं करती हैं।"
        ),
        "kn": (
            "- **LIME ಏಕೆ?** LIME (Local Interpretable Model-agnostic Explanations) ಸಲ್ಲಿಸಿದ ಲೇಖನದ ವ್ಯತ್ಯಾಸಗಳನ್ನು ರಚಿಸಿ ಮಾದರಿಯ ವಿಶ್ವಾಸಾರ್ಹತೆ ಹೇಗೆ ಬದಲಾಗುತ್ತದೆ ಎಂಬುದನ್ನು ಗಮನಿಸುತ್ತದೆ ಮತ್ತು ಅಂತಿಮ ಮುನ್ಸೂಚನೆಯ ಮೇಲೆ ಪ್ರಭಾವ ಬೀರಿದ ನಿರ್ದಿಷ್ಟ ಪದಗಳನ್ನು ಗುರುತಿಸುತ್ತದೆ.\\n"
            "- **ಪದ ಕೊಡುಗೆಗಳು:** ಕೆಂಪು ಪದಗಳು ಮಾದರಿಯನ್ನು ನಕಲಿ (Fake) ಮುನ್ಸೂಚನೆಯತ್ತ ತಳ್ಳುತ್ತವೆ; ಹಸಿರು ಪದಗಳು ನೈಜ (Real) ಕಡೆಗೆ ತಳ್ಳುತ್ತವೆ.\\n"
            "- **LIME ತೂಕ:** ದೊಡ್ಡ ಸಂಪೂರ್ಣ ಮೌಲ್ಯವು ಈ ನಿರ್ದಿಷ್ಟ ಮುನ್ಸೂಚನೆಯ ಮೇಲೆ ಬಲವಾದ ಪ್ರಭಾವವನ್ನು ಸೂಚಿಸುತ್ತದೆ.\\n"
            "- **ಪ್ರಮುಖ ಸೂಚನೆ:** ಪದಗಳ ಆರೋಪಣೆಯು ಮಾದರಿಯು ಕಲಿತ ಸಂಖ್ಯಾಶಾಸ್ತ್ರೀಯ ಮಾದರಿಗಳನ್ನು ವಿವರಿಸುತ್ತದೆ—ಅವು ಸತ್ಯಾಂಶದ ನಿಖರತೆಯನ್ನು ಪರಿಶೀಲಿಸುವುದಿಲ್ಲ."
        ),
        "mr": (
            "- **LIME का?** LIME (Local Interpretable Model-agnostic Explanations) सादर केलेल्या लेखाच्या विविध आवृत्त्या तयार करून मॉडेलचा आत्मविश्वास कसा बदलतो याचे निरीक्षण करते, ज्यामुळे अंतिम भाकितावर कोणत्या विशिष्ट शब्दांचा प्रभाव पडला हे समजते.\\n"
            "- **शब्दांचे योगदान:** लाल शब्द मॉडेलला खोटे (Fake) भाकित करण्याकडे आकर्षित करतात; हिरवे शब्द खरे (Real) भाकिताकडे झुकवतात.\\n"
            "- **LIME वजन:** मोठे निरपेक्ष मूल्य (Absolute weight) या विशिष्ट भाकितावर अधिक प्रभाव दर्शवते.\\n"
            "- **महत्त्वाची नोंद:** शब्द विशेषता केवळ मॉडेलने शिकलेले सांख्यिकीय नमुने स्पष्ट करतात—ते तथ्यात्मक सत्यता तपासत नाहीत."
        ),
    },

    # Dataset Analytics additions
    "sec_dataset_info_prep": {
        "en": "3. Dataset Information & Preprocessing Architecture",
        "hi": "3. डेटासेट जानकारी और प्रीप्रोसेसिंग आर्किटेक्चर",
        "kn": "3. ಡೇಟಾಸೆಟ್ ಮಾಹಿತಿ ಮತ್ತು ಪ್ರಿಪ್ರೊಸೆಸಿಂಗ್ ಆರ್ಕಿಟೆಕ್ಚರ್",
        "mr": "3. डेटासेट माहिती आणि प्रीप्रोसेसिंग आर्किटेक्चर",
    },
    "sub_source_datasets": {
        "en": "Original Source Datasets",
        "hi": "मूल स्रोत डेटासेट",
        "kn": "ಮೂಲ ಮೂಲ ಡೇಟಾಸೆಟ್‌ಗಳು",
        "mr": "मूळ स्रोत डेटासेट",
    },
    "sub_arch_decisions": {
        "en": "Architectural Preprocessing Decisions",
        "hi": "आर्किटेक्चरल प्रीप्रोसेसिंग निर्णय",
        "kn": "ಆರ್ಕಿಟೆಕ್ಚರಲ್ ಪ್ರಿಪ್ರೊಸೆಸಿಂಗ್ ನಿರ್ಧಾರಗಳು",
        "mr": "ಆರ್ಕಿಟೆಕ್ಚರಲ್ ಪ್ರಿಪ್ರೊಸೆಸಿಂಗ್ ನಿರ್ಧಾರಗಳು",
    },
    "sub_prep_summary": {
        "en": "Preprocessing Operations Summary",
        "hi": "प्रीप्रोसेसिंग संचालन सारांश",
        "kn": "ಪ್ರಿಪ್ರೊಸೆಸಿಂಗ್ ಕಾರ್ಯಾಚರಣೆಗಳ ಸಾರಾಂಶ",
        "mr": "प्रीप्रोसेसिंग ऑपरेशन्स सारांश",
    },
    "tbl_dataset_file": {
        "en": "Dataset File",
        "hi": "डेटासेट फ़ाइल",
        "kn": "ಡೇಟಾಸೆಟ್ ಫೈಲ್",
        "mr": "डेटासेट फाइल",
    },
    "tbl_file_size": {
        "en": "File Size",
        "hi": "फ़ाइल का आकार",
        "kn": "ಫೈಲ್ ಗಾತ್ರ",
        "mr": "फाइल आकार",
    },
    "tbl_rows": {
        "en": "Rows",
        "hi": "पंक्तियाँ (Rows)",
        "kn": "ಸಾಲುಗಳು (Rows)",
        "mr": "ओळी (Rows)",
    },
    "tbl_label": {
        "en": "Label",
        "hi": "लेबल",
        "kn": "ಲೇಬಲ್",
        "mr": "लेबल",
    },
    "tbl_classes": {
        "en": "Classes",
        "hi": "वर्ग (Classes)",
        "kn": "ವರ್ಗಗಳು (Classes)",
        "mr": "वर्ग (Classes)",
    },
    "tbl_step": {
        "en": "Step",
        "hi": "चरण (Step)",
        "kn": "ಹಂತ (Step)",
        "mr": "पायरी (Step)",
    },
    "tbl_operation": {
        "en": "Operation",
        "hi": "ऑपरेशन (Operation)",
        "kn": "ಕಾರ್ಯಾಚರಣೆ (Operation)",
        "mr": "ऑपरेशन (Operation)",
    },
    "tbl_news_category": {
        "en": "News Category",
        "hi": "समाचार श्रेणी",
        "kn": "ಸುದ್ದಿ ವರ್ಗ",
        "mr": "बातमी श्रेणी",
    },
    "tbl_count": {
        "en": "Count",
        "hi": "संख्या",
        "kn": "ಸಂಖ್ಯೆ",
        "mr": "संख्या",
    },
    "tbl_percentage": {
        "en": "Percentage",
        "hi": "प्रतिशत",
        "kn": "ಶೇಕಡಾವಾರು",
        "mr": "टक्केवारी",
    },
    "raw_columns_desc": {
        "en": (
            "**Columns present in raw files:**\\n"
            "- `title` (string): Article headline.\\n"
            "- `text` (string): Main body text.\\n"
            "- `subject` (string): Metadata category.\\n"
            "- `date` (string): Publication timestamp."
        ),
        "hi": (
            "**मूल फ़ाइलों में उपस्थित कॉलम:**\\n"
            "- `title` (string): समाचार का शीर्षक।\\n"
            "- `text` (string): मुख्य समाचार पाठ।\\n"
            "- `subject` (string): मेटाडेटा श्रेणी।\\n"
            "- `date` (string): प्रकाशन समय-मुहर।"
        ),
        "kn": (
            "**ಕಚ್ಚಾ ಫೈಲ್‌ಗಳಲ್ಲಿರುವ ಕಾಲಮ್‌ಗಳು:**\\n"
            "- `title` (string): ಲೇಖನದ ಮುಖ್ಯಾಂಶ.\\n"
            "- `text` (string): ಮುಖ್ಯ ಪಠ್ಯ.\\n"
            "- `subject` (string): ಮೆಟಾಡೇಟಾ ವರ್ಗ.\\n"
            "- `date` (string): ಪ್ರಕಟಣೆ ದಿನಾಂಕ."
        ),
        "mr": (
            "**मूळ फाइल्समधील कॉलम:**\\n"
            "- `title` (string): बातमीचे शीर्षक.\\n"
            "- `text` (string): मुख्य बातमी मजकूर.\\n"
            "- `subject` (string): मेटाडेटा श्रेणी.\\n"
            "- `date` (string): प्रकाशन तारीख."
        ),
    },
    "split_verification_box": {
        "en": "**Split Verification Status:** {status} | Cross-partition exact text overlaps: {overlaps} | Body near-duplicate pairs at 0.80 Jaccard threshold: {pairs}",
        "hi": "**विभाजन सत्यापन स्थिति:** {status} | क्रॉस-पार्टीशन सटीक पाठ ओवरलैप: {overlaps} | 0.80 जकार्ड सीमा पर निकट-डुप्लिकेट जोड़े: {pairs}",
        "kn": "**ವಿಭಜನೆ ಪರಿಶೀಲನೆ ಸ್ಥಿತಿ:** {status} | ಕ್ರಾಸ್-ಪಾರ್ಟಿಷನ್ ನಿಖರ ಪಠ್ಯ ಅತಿಕ್ರಮಣಗಳು: {overlaps} | 0.80 ಜಾಕಾರ್ಡ್ ಮಿತಿಯಲ್ಲಿ ನಕಲಿ-ಸಮೀಪದ ಜೋಡಿಗಳು: {pairs}",
        "mr": "**विभाजन पडताळणी स्थिती:** {status} | क्रॉस-पार्टिशन तंतोतंत मजकूर ओव्हरलॅप: {overlaps} | 0.80 जॅकार्ड मर्यादेवर जवळचे-डुप्लिकेट जोड्या: {pairs}",
    },
    "msg_metrics_not_found": {
        "en": "Metrics not found. Please verify that `reports/dataset_metrics.json` exists.",
        "hi": "मेट्रिक्स नहीं मिले। कृपया सत्यापित करें कि `reports/dataset_metrics.json` मौजूद है।",
        "kn": "ಮೆಟ್ರಿಕ್ಸ್ ಕಂಡುಬಂದಿಲ್ಲ. ದಯವಿಟ್ಟು `reports/dataset_metrics.json` ಅಸ್ತಿತ್ವದಲ್ಲಿದೆಯೇ ಎಂದು ಪರಿಶೀಲಿಸಿ.",
        "mr": "मेट्रिक्स आढळले नाहीत. कृपया `reports/dataset_metrics.json` अस्तित्वात असल्याची खात्री करा.",
    },

    # Model Evaluation additions
    "sec_per_class_metrics": {
        "en": "3. Per-Class Precision, Recall & F1-Scores",
        "hi": "3. प्रति-वर्ग प्रेसिजन, रिकॉल और F1-स्कोर",
        "kn": "3. ಪ್ರತಿ-ವರ್ಗದ ನಿಖರತೆ (Precision), ಮರುಸ್ಥಾಪನೆ (Recall) ಮತ್ತು F1-ಅಂಕಗಳು",
        "mr": "3. प्रति-वर्ग प्रिसिजन, रिकॉल आणि F1-स्कोअर",
    },
    "per_class_desc": {
        "en": "Examining per-class performance is vital in fake news detection to ensure the model does not disproportionately miss Fake news (false negatives) or misclassify legitimate reporting (false positives).",
        "hi": "फर्जी समाचार पहचान में प्रति-वर्ग प्रदर्शन की जांच करना महत्वपूर्ण है ताकि यह सुनिश्चित हो सके कि मॉडल अत्यधिक रूप से फर्जी समाचारों को न चूके (False Negatives) या वैध रिपोर्टिंग को गलत वर्गीकृत न करे (False Positives)।",
        "kn": "ನಕಲಿ ಸುದ್ದಿ ಪತ್ತೆಯಲ್ಲಿ ಪ್ರತಿ-ವರ್ಗದ ಕಾರ್ಯಕ್ಷಮತೆಯನ್ನು ಪರೀಕ್ಷಿಸುವುದು ಅತ್ಯಗತ್ಯ, ಇದರಿಂದಾಗಿ ಮಾದರಿಯು ನಕಲಿ ಸುದ್ದಿಗಳನ್ನು ಅತಿಯಾಗಿ ತಪ್ಪಿಸುವುದಿಲ್ಲ (False Negatives) ಅಥವಾ ಕಾನೂನುಬದ್ಧ ವರದಿಗಳನ್ನು ತಪ್ಪಾಗಿ ವರ್ಗೀಕರಿಸುವುದಿಲ್ಲ (False Positives).",
        "mr": "खोट्या बातम्या शोधण्यात प्रति-वर्ग कामगिरी तपासणे अत्यंत महत्त्वाचे आहे, जेणेकरून मॉडेल खोट्या बातम्या गमावणार नाही (False Negatives) किंवा कायदेशीर बातम्यांचे चुकीचे वर्गीकरण करणार नाही (False Positives).",
    },
    "sec_confusion_matrices": {
        "en": "4. Confusion Matrices",
        "hi": "4. कन्फ्यूजन मैट्रिसेस (Confusion Matrices)",
        "kn": "4. ಕನ್ಫ್ಯೂಷನ್ ಮ್ಯಾಟ್ರಿಕ್ಸ್ (Confusion Matrices)",
        "mr": "4. कन्फ्युजन मॅट्रिसेस (Confusion Matrices)",
    },
    "confusion_matrices_desc": {
        "en": "Actual validation confusion matrix counts (rows: True Label, columns: Predicted Label):",
        "hi": "वास्तविक सत्यापन कन्फ्यूजन मैट्रिक्स गणना (पंक्तियाँ: वास्तविक लेबल, कॉलम: अनुमानित लेबल):",
        "kn": "ನೈಜ ಮೌಲ್ಯಮಾಪನ ಕನ್ಫ್ಯೂಷನ್ ಮ್ಯಾಟ್ರಿಕ್ಸ್ ಎಣಿಕೆಗಳು (ಸಾಲುಗಳು: ನಿಜವಾದ ಲೇಬಲ್, ಕಾಲಮ್‌ಗಳು: ಊಹಿಸಲಾದ ಲೇಬಲ್):",
        "mr": "वास्तविक पडताळणी कन्फ्युजन मॅट्रिक्स गणना (ओळी: वास्तविक लेबल, स्तंभ: भाकित लेबल):",
    },
    "sec_visual_benchmarks": {
        "en": "6. Visual Benchmarks & Feature Ablation",
        "hi": "6. दृश्य बेंचमार्क और विशेषता पृथक्करण (Feature Ablation)",
        "kn": "6. ದೃಶ್ಯ ಬೆಂಚ್‌ಮಾರ್ಕ್‌ಗಳು ಮತ್ತು ವೈಶಿಷ್ಟ್ಯ ಅಬ್ಲೇಶನ್ (Feature Ablation)",
        "mr": "6. व्हिज्युअल बेंचमार्क आणि वैशिष्ट्य विलगता (Feature Ablation)",
    },
    "sub_feature_ablation": {
        "en": "Feature Ablation: Title Only vs. Body Text Only vs. Combined",
        "hi": "विशेषता पृथक्करण: केवल शीर्षक बनाम केवल मुख्य पाठ बनाम संयुक्त",
        "kn": "ವೈಶಿಷ್ಟ್ಯ ಅಬ್ಲೇಶನ್: ಶೀರ್ಷಿಕೆ ಮಾತ್ರ ವಿರುದ್ಧ ಮುಖ್ಯ ಪಠ್ಯ ಮಾತ್ರ ವಿರುದ್ಧ ಸಂಯೋಜಿತ",
        "mr": "वैशिष्ट्य पृथक्करण: फक्त शीर्षक विरुद्ध फक्त बातमी मजकूर विरुद्ध एकत्रित",
    },
    "ablation_desc": {
        "en": "The ablation study confirms that concatenating headline and body text provides superior discriminative power over using either alone, as headlines capture sensationalist framing while body text captures journalistic vocabulary.",
        "hi": "पृथक्करण अध्ययन पुष्टि करता है कि शीर्षक और मुख्य पाठ को जोड़ना किसी एक का उपयोग करने की तुलना में बेहतर विभेदन क्षमता प्रदान करता है, क्योंकि शीर्षक सनसनीखेज ढांचे को पकड़ते हैं जबकि मुख्य पाठ पत्रकारिता शब्दावली को पकड़ता है।",
        "kn": "ಮುಖ್ಯಾಂಶ ಮತ್ತು ಮುಖ್ಯ ಪಠ್ಯವನ್ನು ಒಟ್ಟುಗೂಡಿಸುವುದು ಪ್ರತ್ಯೇಕವಾಗಿ ಬಳಸುವುದಕ್ಕಿಂತ ಉತ್ತಮವಾದ ವಿವೇಚನಾ ಶಕ್ತಿಯನ್ನು ಒದಗಿಸುತ್ತದೆ ಎಂದು ಈ ಅಧ್ಯಯನವು ಖಚಿತಪಡಿಸುತ್ತದೆ.",
        "mr": "शीर्षक आणि मुख्य मजकूर एकत्र जोडल्याने कोणत्याही एकाचा वापर करण्यापेक्षा उत्कृष्ट वर्गीकरण क्षमता मिळते, कारण शीर्षके खळबळजनक भाषा पकडतात तर मुख्य मजकूर पत्रकारिता शब्दसंग्रह पकडतो.",
    },
    "held_out_cm_title": {
        "en": "**Held-Out Test Confusion Matrix Counts:**",
        "hi": "**अलग रखे गए परीक्षण (Held-Out Test) कन्फ्यूजन मैट्रिक्स गणना:**",
        "kn": "**ಮೀಸಲಿಟ್ಟ ಪರೀಕ್ಷಾ (Held-Out Test) ಕನ್ಫ್ಯೂಷನ್ ಮ್ಯಾಟ್ರಿಕ್ಸ್ ಎಣಿಕೆಗಳು:**",
        "mr": "**राखीव चाचणी (Held-Out Test) कन्फ्युजन मॅट्रिक्स गणना:**",
    },
    "cm_caption": {
        "en": "True Negatives (Fake identified as Fake): {tn:,} | False Positives (Fake identified as Real): {fp:,} | False Negatives (Real identified as Fake): {fn:,} | True Positives (Real identified as Real): {tp:,}",
        "hi": "ट्रू नेगेटिव्स (फर्जी को फर्जी पहचाना): {tn:,} | फॉल्स पॉजिटिव्स (फर्जी को सच्चा पहचाना): {fp:,} | फॉल्स नेगेटिव्स (सच्चे को फर्जी पहचाना): {fn:,} | ट्रू पॉजिटिव्स (सच्चे को सच्चा पहचाना): {tp:,}",
        "kn": "ಟ್ರೂ ನೆಗೆಟಿವ್ಸ್ (ನಕಲಿ ಎಂದು ಸರಿಯಾಗಿ ಗುರುತಿಸಲಾಗಿದೆ): {tn:,} | ಫಾಲ್ಸ್ ಪಾಸಿಟಿವ್ಸ್ (ನಕಲಿಯನ್ನು ನೈಜ ಎಂದು ತಪ್ಪಾಗಿ ಗುರುತಿಸಲಾಗಿದೆ): {fp:,} | ಫಾಲ್ಸ್ ನೆಗೆಟಿವ್ಸ್ (ನೈಜವನ್ನು ನಕಲಿ ಎಂದು ತಪ್ಪಾಗಿ ಗುರುತಿಸಲಾಗಿದೆ): {fn:,} | ಟ್ರೂ ಪಾಸಿಟಿವ್ಸ್ (ನೈಜ ಎಂದು ಸರಿಯಾಗಿ ಗುರುತಿಸಲಾಗಿದೆ): {tp:,}",
        "mr": "ट्रू निगेटिव्ह (खोट्याला खोटे ओळखले): {tn:,} | फॉल्स पॉझिटिव्ह (खोट्याला खरे ओळखले): {fp:,} | फॉल्स निगेटिव्ह (खऱ्याला खोटे ओळखले): {fn:,} | ट्रू पॉझिटिव्ह (खऱ्याला खरे ओळखले): {tp:,}",
    },
    "msg_eval_not_found": {
        "en": "Evaluation report `reports/corrected_v5/model_comparison.json` was not found.",
        "hi": "मूल्यांकन रिपोर्ट `reports/corrected_v5/model_comparison.json` नहीं मिली।",
        "kn": "ಮೌಲ್ಯಮಾಪನ ವರದಿ `reports/corrected_v5/model_comparison.json` ಕಂಡುಬಂದಿಲ್ಲ.",
        "mr": "मूल्यमापन अहवाल `reports/corrected_v5/model_comparison.json` आढळला नाही.",
    },

    # About additions
    "card_audience_header": {
        "en": "Target Audience",
        "hi": "लक्षित दर्शक",
        "kn": "ಉದ್ದೇಶಿತ ಬಳಕೆದಾರರು",
        "mr": "लक्षित वाचकवर्ग",
    },
    "audience_title": {
        "en": "👥 Who Is TruthLens For?",
        "hi": "👥 TruthLens किसके लिए है?",
        "kn": "👥 TruthLens ಯಾರಿಗಾಗಿ?",
        "mr": "👥 TruthLens कोणासाठी आहे?",
    },
    "sec_challenge_solution": {
        "en": "The Challenge & Our Solution",
        "hi": "चुनौती और हमारा समाधान",
        "kn": "ಸವಾಲು ಮತ್ತು ನಮ್ಮ ಪರಿಹಾರ",
        "mr": "आव्हान आणि आमचे समाधान",
    },
    "prob_title": {
        "en": "⚠️ The Problem Statement",
        "hi": "⚠️ समस्या कथन",
        "kn": "⚠️ ಸಮಸ್ಯೆಯ ಹೇಳಿಕೆ",
        "mr": "⚠️ समस्येचे स्वरूप",
    },
    "sol_title": {
        "en": "💡 The TruthLens Solution",
        "hi": "💡 TruthLens का समाधान",
        "kn": "💡 TruthLens ಪರಿಹಾರ",
        "mr": "💡 TruthLens तोडगा",
    },
    "sec_key_features": {
        "en": "Key System Features",
        "hi": "प्रमुख प्रणाली विशेषताएं",
        "kn": "ಪ್ರಮುಖ ಸಿಸ್ಟಮ್ ವೈಶಿಷ್ಟ್ಯಗಳು",
        "mr": "प्रमुख प्रणाली वैशिष्ट्ये",
    },
    "feat1_title": {
        "en": "📰 Real-Time News Analysis",
        "hi": "📰 वास्तविक समय समाचार विश्लेषण",
        "kn": "📰 ನೈಜ-ಸಮಯದ ಸುದ್ದಿ ವಿಶ್ಲೇಷಣೆ",
        "mr": "📰 रीअल-टाइम बातमी विश्लेषण",
    },
    "feat1_desc": {
        "en": "Paste any article or headline to receive immediate classification. Supports pre-loaded sample articles, text length validation, and instant reset.",
        "hi": "तत्काल वर्गीकरण प्राप्त करने के लिए कोई भी लेख या शीर्षक चिपकाएं। पूर्व-लोड किए गए नमूना लेख, पाठ लंबाई सत्यापन और त्वरित रीसेट का समर्थन करता है।",
        "kn": "ತಕ್ಷಣದ ವರ್ಗೀಕರಣವನ್ನು ಪಡೆಯಲು ಯಾವುದೇ ಲೇಖನ ಅಥವಾ ಮುಖ್ಯಾಂಶವನ್ನು ಅಂಟಿಸಿ. ಪೂರ್ವ-ಲೋಡ್ ಮಾಡಿದ ಮಾದರಿ ಲೇಖನಗಳು ಮತ್ತು ತ್ವರಿತ ಮರುಹೊಂದಿಕೆಯನ್ನು ಬೆಂಬಲಿಸುತ್ತದೆ.",
        "mr": "त्वरित वर्गीकरण मिळवण्यासाठी कोणताही लेख किंवा शीर्षक पेस्ट करा. पूर्व-लोड केलेले नमुना लेख आणि त्वरित रीसेटला समर्थन देते.",
    },
    "feat2_title": {
        "en": "🔍 LIME Explainability",
        "hi": "🔍 LIME व्याख्यात्मकता",
        "kn": "🔍 LIME ವಿವರಣಾತ್ಮಕತೆ",
        "mr": "🔍 LIME स्पष्टीकरणात्मकता",
    },
    "feat2_desc": {
        "en": "Interactive horizontal contribution charts and highlighted in-context text showing which words pushed the model toward Fake (Red) or Real (Green).",
        "hi": "संवादात्मक क्षैतिज योगदान चार्ट और हाइलाइट किया गया प्रासंगिक पाठ जो दिखाता है कि किन शब्दों ने मॉडल को फर्जी (लाल) या सच्चे (हरा) की ओर धकेला।",
        "kn": "ಯಾವ ಪದಗಳು ಮಾದರಿಯನ್ನು ನಕಲಿ (ಕೆಂಪು) ಅಥವಾ ನೈಜ (ಹಸಿರು) ಕಡೆಗೆ ತಳ್ಳಿದವು ಎಂಬುದನ್ನು ತೋರಿಸುವ ಸಂವಾದಾತ್ಮಕ ಕೊಡುಗೆ ಚಾರ್ಟ್‌ಗಳು.",
        "mr": "कोणत्या शब्दांनी मॉडेलला खोट्या (लाल) किंवा खऱ्या (हिरवा) कडे झुकवले हे दर्शवणारे परस्परसंवादी योगदान तक्ते.",
    },
    "feat3_title": {
        "en": "📊 Transparent Analytics",
        "hi": "📊 पारदर्शी विश्लेषण",
        "kn": "📊 ಪಾರದರ್ಶಕ ವಿಶ್ಲೇಷಣೆ",
        "mr": "📊 पारदर्शक विश्लेषण",
    },
    "feat3_desc": {
        "en": "Dedicated pages for dataset exploration, publisher leakage audit, multi-model validation tables, and held-out test confusion matrices.",
        "hi": "डेटासेट अन्वेषण, प्रकाशक लीकेज ऑडिट, बहु-मॉडल सत्यापन तालिका और परीक्षण कन्फ्यूजन मैट्रिसेस के लिए समर्पित पृष्ठ।",
        "kn": "ಡೇಟಾಸೆಟ್ ಅನ್ವೇಷಣೆ, ಪ್ರಕಾಶಕರ ಸೋರಿಕೆ ಲೆಕ್ಕಪರಿಶೋಧನೆ ಮತ್ತು ಬಹು-ಮಾದರಿ ಮೌಲ್ಯಮಾಪನ ಕೋಷ್ಟಕಗಳಿಗಾಗಿ ಮೀಸಲಾದ ಪುಟಗಳು.",
        "mr": "डेटासेट अन्वेषण, प्रकाशक गळती ऑडिट, बहु-मॉडेल पडताळणी तक्ते आणि चाचणी कन्फ्युजन मॅट्रिक्ससाठी समर्पित पृष्ठे.",
    },
    "sec_demo_guide": {
        "en": "How TruthLens Assists in College Demonstrations",
        "hi": "कॉलेज प्रदर्शनों में TruthLens कैसे सहायता करता है",
        "kn": "ಕಾಲೇಜು ಪ್ರಾತ್ಯಕ್ಷಿಕೆಗಳಲ್ಲಿ TruthLens ಹೇಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ",
        "mr": "कॉलेज प्रात्यक्षिकांमध्ये TruthLens कशी मदत करते",
    },

    # Limitations additions
    "sec_rec_practices": {
        "en": "Recommended Verification Practices",
        "hi": "अनुशंसित सत्यापन प्रथाएं",
        "kn": "ಶಿಫಾರಸು ಮಾಡಲಾದ ಪರಿಶೀಲನಾ ಅಭ್ಯಾಸಗಳು",
        "mr": "शिफारस केलेल्या पडताळणी पद्धती",
    },
}

with open("translations.py", "r", encoding="utf-8") as f:
    content = f.read()

# We will inject the new keys into each language section of TRANSLATIONS
for lang in ["en", "hi", "kn", "mr"]:
    block_lines = []
    for k, lang_dict in NEW_KEYS.items():
        val = lang_dict[lang]
        if "\n" in val:
            formatted = f'        "{k}": (\n'
            for line in val.split("\n"):
                escaped = line.replace('"', '\\"')
                formatted += f'            "{escaped}\\n"\n'
            formatted = formatted.rstrip("\n") + "\n        ),\n"
        else:
            escaped = val.replace('"', '\\"')
            formatted = f'        "{k}": "{escaped}",\n'
        block_lines.append(formatted)

    addition = "\n        # Additional UI Keys\n" + "".join(block_lines)

    if lang == "en":
        target = '        "verification_checklist_header": "Responsible Fact-Checking Checklist",\n        "checklist_desc": "Always verify suspicious news using multi-source cross-referencing, author credentials verification, official government records, and verified news agency dispatches.",'
    elif lang == "hi":
        target = '        "verification_checklist_header": "जिम्मेदार तथ्य-जांच चेकलिस्ट",\n        "checklist_desc": "हमेशा बहु-स्रोत क्रॉस-रेफरेंसिंग, लेखक क्रेडेंशियल, सरकारी रिकॉर्ड और सत्यापित समाचार एजेंसियों के माध्यम से समाचारों की पुष्टि करें।",'
    elif lang == "kn":
        target = '        "verification_checklist_header": "ಜವಾಬ್ದಾರಿಯುತ ಸತ್ಯ-ಪರಿಶೀಲನಾ ಪರಿಶೀಲನಾಪಟ್ಟಿ",\n        "checklist_desc": "ಯಾವಾಗಲೂ ಬಹು-ಮೂಲ ಪರಿಶೀಲನೆ, ಲೇಖಕರ ರುಜುವಾತುಗಳು ಮತ್ತು ಅಧಿಕೃತ ಸರ್ಕಾರಿ ದಾಖಲೆಗಳ ಮೂಲಕ ಸುದ್ದಿಗಳನ್ನು ದೃಢೀಕರಿಸಿ.",'
    elif lang == "mr":
        target = '        "verification_checklist_header": "जबाबदार तथ्य-तपासणी चेकलिस्ट",\n        "checklist_desc": "नेहमी बहु-स्त्रोत पडताळणी, लेखकाची ओळख आणि अधिकृत सरकारी नोंदींद्वारे बातम्यांची पुष्टी करा.",'

    if target in content:
        content = content.replace(target, target + addition)
    else:
        print(f"ERROR: Could not find target insertion point for lang {lang}")
        sys.exit(1)

with open("translations.py", "w", encoding="utf-8") as f:
    f.write(content)

print(f"Successfully added {len(NEW_KEYS)} new keys across all 4 languages.")
