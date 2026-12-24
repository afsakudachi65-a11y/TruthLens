"""
Script to add hero_headline, hero_description, footer_branding, and footer_note to translations.py.
"""

NEW_HOMEPAGE_KEYS = {
    "hero_headline": {
        "en": "See Beyond the Headlines.",
        "hi": "हेडलाइंस से परे सच देखें।",
        "kn": "ಮುಖ್ಯಾಂಶಗಳನ್ನು ಮೀರಿ ಸತ್ಯವನ್ನು ನೋಡಿ.",
        "mr": "हेडलाइन्सपलीकडील सत्य पहा.",
    },
    "hero_description": {
        "en": "AI-powered fake news detection delivering instant classification with transparent, word-level explainable results.",
        "hi": "एआई-संचालित फर्जी समाचार पहचान प्रणाली जो पारदर्शी, शब्द-स्तरीय व्याख्यात्मक परिणामों के साथ त्वरित वर्गीकरण प्रदान करती है।",
        "kn": "ಪಾರದರ್ಶಕ, ಪದ-ಮಟ್ಟದ ವಿವರಣಾತ್ಮಕ ಫಲಿತಾಂಶಗಳೊಂದಿಗೆ ತಕ್ಷಣದ ವರ್ಗೀಕರಣವನ್ನು ಒದಗಿಸುವ ಎಐ-ಚಾಲಿತ ನಕಲಿ ಸುದ್ದಿ ಪತ್ತೆ ವ್ಯವಸ್ಥೆ.",
        "mr": "पारदर्शक, शब्द-स्तरीय स्पष्टीकरणात्मक परिणामांसह त्वरित वर्गीकरण देणारी एआय-आधारित बनावट बातमी शोध प्रणाली.",
    },
    "footer_branding": {
        "en": "TruthLens · AI-Powered Fake News Detection with Explainable Results",
        "hi": "TruthLens · व्याख्यात्मक परिणामों के साथ एआई-संचालित फर्जी समाचार पहचान प्रणाली",
        "kn": "TruthLens · ವಿವರಣಾತ್ಮಕ ಫಲಿತಾಂಶಗಳೊಂದಿಗೆ ಎಐ-ಚಾಲಿತ ನಕಲಿ ಸುದ್ದಿ ಪತ್ತೆ ವ್ಯವಸ್ಥೆ",
        "mr": "TruthLens · स्पष्टीकरणात्मक परिणामांसह एआय-आधारित बनावट बातमी शोध प्रणाली",
    },
    "footer_note": {
        "en": "Statistical pattern detection tool based on machine learning. Predictions do not constitute independent factual verification. Always verify critical news with authoritative sources.",
        "hi": "मशीन लर्निंग पर आधारित सांख्यिकीय पैटर्न पहचान उपकरण। भविष्यवाणियां स्वतंत्र तथ्यात्मक सत्यापन नहीं हैं। हमेशा आधिकारिक स्रोतों से महत्वपूर्ण समाचारों की पुष्टि करें।",
        "kn": "ಮೆಷಿನ್ ಲರ್ನಿಂಗ್ ಆಧಾರಿತ ಸಂಖ್ಯಾಶಾಸ್ತ್ರೀಯ ಮಾದರಿ ಪತ್ತೆ ಸಾಧನ. ಮುನ್ಸೂಚನೆಗಳು ಸ್ವತಂತ್ರ ಸತ್ಯ ಪರಿಶೀಲನೆಯನ್ನು ಒಳಗೊಂಡಿರುವುದಿಲ್ಲ. ಯಾವಾಗಲೂ ಅಧಿಕೃತ ಮೂಲಗಳೊಂದಿಗೆ ಪ್ರಮುಖ ಸುದ್ದಿಗಳನ್ನು ಪರಿಶೀಲಿಸಿ.",
        "mr": "मशीन लर्निंगवर आधारित सांख्यिकीय नमुना शोध साधन. भाकिते ही स्वतंत्र तथ्यात्मक पडताळणी मानली जाऊ नयेत. नेहमी अधिकृत स्रोतांद्वारे महत्त्वाच्या बातम्यांची खात्री करा.",
    },
}

with open("translations.py", "r", encoding="utf-8") as f:
    content = f.read()

for lang in ["en", "hi", "kn", "mr"]:
    lines = []
    for k, v in NEW_HOMEPAGE_KEYS.items():
        val = v[lang]
        lines.append(f'        "{k}": "{val}",\n')
    addition = "\n        # Homepage Redesign Keys\n" + "".join(lines)

    if lang == "en":
        target = '        "verification_checklist_header": "Responsible Fact-Checking Checklist",\n'
    elif lang == "hi":
        target = '        "verification_checklist_header": "जिम्मेदार तथ्य-जांच चेकलिस्ट",\n'
    elif lang == "kn":
        target = '        "verification_checklist_header": "ಜವಾಬ್ದಾರಿಯುತ ಸತ್ಯ-ಪರಿಶೀಲನಾ ಪರಿಶೀಲನಾಪಟ್ಟಿ",\n'
    elif lang == "mr":
        target = '        "verification_checklist_header": "जबाबदार तथ्य-तपासणी चेकलिस्ट",\n'
    content = content.replace(target, target + addition)

with open("translations.py", "w", encoding="utf-8") as f:
    f.write(content)

print(f"Added {len(NEW_HOMEPAGE_KEYS)} keys to all 4 languages.")
