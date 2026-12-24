"""
Script to add dashboard-specific translation keys to translations.py across all 4 languages.
"""

DASHBOARD_KEYS = {
    "chart_split_title": {
        "en": "Partition Splits (Train 70% / Val 15% / Test 15%)",
        "hi": "विभाजन स्प्लिट्स (प्रशिक्षण 70% / सत्यापन 15% / परीक्षण 15%)",
        "kn": "ವಿಭಜನಾ ಸ್ಪ್ಲಿಟ್‌ಗಳು (ತರಬೇತಿ 70% / ಮೌಲ್ಯಮಾಪನ 15% / ಪರೀಕ್ಷೆ 15%)",
        "mr": "विभाजन स्प्लिट्स (प्रशिक्षण 70% / पडताळणी 15% / चाचणी 15%)",
    },
    "chart_split_xlabel": {
        "en": "Data Partition",
        "hi": "डेटा विभाजन",
        "kn": "ಡೇಟಾ ವಿಭಜನೆ",
        "mr": "डेटा विभाजन",
    },
    "chart_split_ylabel": {
        "en": "Record Count",
        "hi": "रिकॉर्ड संख्या",
        "kn": "ದಾಖಲೆಗಳ ಸಂಖ್ಯೆ",
        "mr": "नोंदींची संख्या",
    },
    "chart_leakage_title": {
        "en": "Publisher Wire Tag Bias (Reuters Header Stamps)",
        "hi": "प्रकाशक वायर टैग पूर्वाग्रह (रॉयटर्स हेडर स्टैम्प्स)",
        "kn": "ಪ್ರಕಾಶಕರ ವೈರ್ ಟ್ಯಾಗ್ ಪಕ್ಷಪಾತ (ರಾಯಿಟರ್ಸ್ ಹೆಡರ್ ಸ್ಟ್ಯಾಂಪ್‌ಗಳು)",
        "mr": "प्रकाशक वायर टॅग पूर्वग्रह (रॉयटर्स हेडर स्टॅम्प)",
    },
    "chart_models_title": {
        "en": "Candidate Architecture Validation Macro F1 Comparison",
        "hi": "उम्मीदवार मॉडल सत्यापन मैक्रो F1 तुलना",
        "kn": "ಮಾದರಿ ಮೌಲ್ಯಮಾಪನ ಮ್ಯಾಕ್ರೋ F1 ಹೋಲಿಕೆ",
        "mr": "मॉडेल पडताळणी मॅक्रो F1 तुलना",
    },
    "cm_val_title": {
        "en": "Validation Confusion Matrix",
        "hi": "सत्यापन कन्फ्यूजन मैट्रिक्स",
        "kn": "ಮೌಲ್ಯಮಾಪನ ಕನ್ಫ್ಯೂಷನ್ ಮ್ಯಾಟ್ರಿಕ್ಸ್",
        "mr": "पडताळणी कन्फ्युजन मॅट्रिक्स",
    },
    "cm_test_title": {
        "en": "Held-Out Test Confusion Matrix (Unseen 5,824 Records)",
        "hi": "परीक्षण कन्फ्यूजन मैट्रिक्स (अदृश्य 5,824 रिकॉर्ड)",
        "kn": "ಮೀಸಲಿಟ್ಟ ಪರೀಕ್ಷಾ ಕನ್ಫ್ಯೂಷನ್ ಮ್ಯಾಟ್ರಿಕ್ಸ್ (5,824 ದಾಖಲೆಗಳು)",
        "mr": "राखीव चाचणी कन्फ्युजन मॅट्रिक्स (अदृश्य 5,824 नोंदी)",
    },
    "card_status_active": {
        "en": "Active Production Model",
        "hi": "सक्रिय उत्पादन मॉडल",
        "kn": "ಸಕ್ರಿಯ ಉತ್ಪಾದನಾ ಮಾದರಿ",
        "mr": "सक्रिय उत्पादन मॉडेल",
    },
}

with open("translations.py", "r", encoding="utf-8") as f:
    content = f.read()

for lang in ["en", "hi", "kn", "mr"]:
    lines = []
    for k, v in DASHBOARD_KEYS.items():
        val = v[lang]
        lines.append(f'        "{k}": "{val}",\n')
    addition = "\n        # Dashboard UI Keys\n" + "".join(lines)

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

print(f"Successfully added {len(DASHBOARD_KEYS)} dashboard keys across all 4 languages.")
