new_badges = {
    'hero_badge_model': {
        'en': 'Linear SVM (v5 Active)',
        'hi': 'लीनियर एसवीएम (v5 सक्रिय)',
        'kn': 'ಲೀನಿಯರ್ ಎಸ್‌ವಿಎಂ (v5 ಸಕ್ರಿಯ)',
        'mr': 'लिनियर एसव्हीएम (v5 सक्रिय)'
    },
    'hero_badge_multilingual': {
        'en': '4 Languages Supported',
        'hi': '4 भाषाएं समर्थित',
        'kn': '4 ಭಾಷೆಗಳು ಬೆಂಬಲಿತವಾಗಿದೆ',
        'mr': '4 भाषा समर्थित'
    },
    'hero_badge_xai': {
        'en': 'Explainable AI (LIME)',
        'hi': 'व्याख्यात्मक एआई (LIME)',
        'kn': 'ವಿವರಣಾತ್ಮಕ ಎಐ (LIME)',
        'mr': 'स्पष्टीकरणात्मक एआय (LIME)'
    }
}

with open('translations.py', 'r', encoding='utf-8') as f:
    content = f.read()

for lang in ['en', 'hi', 'kn', 'mr']:
    lines = []
    for k, v in new_badges.items():
        val = v[lang]
        lines.append(f'        "{k}": "{val}",\n')
    addition = ''.join(lines)
    if lang == 'en':
        target = '        "hero_eyebrow": "TruthLens · News Analysis",\n'
    elif lang == 'hi':
        target = '        "hero_eyebrow": "TruthLens · समाचार विश्लेषण",\n'
    elif lang == 'kn':
        target = '        "hero_eyebrow": "TruthLens · ಸುದ್ದಿ ವಿಶ್ಲೇಷಣೆ",\n'
    elif lang == 'mr':
        target = '        "hero_eyebrow": "TruthLens · बातमी विश्लेषण",\n'
    content = content.replace(target, target + addition)

with open('translations.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('Badges added successfully!')
