import os

NEW_KEYS = {
    "news_cat_all_news": {
        "en": "All News",
        "hi": "सभी समाचार",
        "kn": "ಎಲ್ಲಾ ಸುದ್ದಿ",
        "mr": "सर्व बातम्या",
    },
    "news_cat_international": {
        "en": "International",
        "hi": "अंतर्राष्ट्रीय",
        "kn": "ಅಂತಾರಾಷ್ಟ್ರೀಯ",
        "mr": "आंतरराष्ट्रीय",
    },
    "news_cat_entertainment": {
        "en": "Entertainment",
        "hi": "मनोरंजन",
        "kn": "ಮನರಂಜನೆ",
        "mr": "मनोरंजन",
    },
    "news_no_articles_category": {
        "en": "No articles are currently available for this category. Try refreshing the news feed.",
        "hi": "इस श्रेणी के लिए वर्तमान में कोई लेख उपलब्ध नहीं हैं। कृपया समाचार फ़ीड को ताज़ा करने का प्रयास करें।",
        "kn": "ಈ ವರ್ಗಕ್ಕೆ ಪ್ರಸ್ತುತ ಯಾವುದೇ ಲೇಖನಗಳು ಲಭ್ಯವಿಲ್ಲ. ದಯವಿಟ್ಟು ಸುದ್ದಿ ಫೀಡ್ ಅನ್ನು ರಿಫ್ರೆಶ್ ಮಾಡಲು ಪ್ರಯತ್ನಿಸಿ.",
        "mr": "या श्रेणीसाठी सध्या कोणतेही लेख उपलब्ध नाहीत. कृपया बातम्या फीड रिफ्रेश करण्याचा प्रयत्न करा.",
    },
    "news_no_articles_filter": {
        "en": "No articles are currently available for this filter. Try refreshing the news feed.",
        "hi": "इस फ़िल्टर के लिए वर्तमान में कोई लेख उपलब्ध नहीं हैं। कृपया समाचार फ़ीड को ताज़ा करने का प्रयास करें।",
        "kn": "ಈ ಫಿಲ್ಟರ್‌ಗಾಗಿ ಪ್ರಸ್ತುತ ಯಾವುದೇ ಲೇಖನಗಳು ಲಭ್ಯವಿಲ್ಲ. ದಯವಿಟ್ಟು ಸುದ್ದಿ ಫೀಡ್ ಅನ್ನು ರಿಫ್ರೆಶ್ ಮಾಡಲು ಪ್ರಯತ್ನಿಸಿ.",
        "mr": "या फिल्टरसाठी सध्या कोणतेही लेख उपलब्ध नाहीत. कृपया बातम्या फीड रिफ्रेश करण्याचा प्रयत्न करा.",
    },
}

with open("translations.py", "r", encoding="utf-8") as f:
    text = f.read()

anchor_lines = {
    "en": '"sec_active_analysis_title": "📊 Live News Analysis Result",',
    "hi": '"sec_active_analysis_title": "📊 लाइव समाचार विश्लेषण परिणाम",',
    "kn": '"sec_active_analysis_title": "📊 ಲೈವ್ ಸುದ್ದಿ ವಿಶ್ಲೇಷಣೆ ಫಲಿತಾಂಶ",',
    "mr": '"sec_active_analysis_title": "📊 थेट बातमी विश्लेषण निकाल",',
}

for lang in ["en", "hi", "kn", "mr"]:
    anchor = anchor_lines[lang]
    if anchor not in text:
        print(f"Error: anchor for {lang} not found!")
        continue
    
    insert_str = "\n"
    for k, v_map in NEW_KEYS.items():
        v = v_map[lang].replace('"', '\\"')
        insert_str += f'        "{k}": "{v}",\n'
    
    replacement = anchor + insert_str
    text = text.replace(anchor, replacement, 1)
    print(f"Added keys for {lang}")

with open("translations.py", "w", encoding="utf-8") as f:
    f.write(text)

print("translations.py successfully updated!")
