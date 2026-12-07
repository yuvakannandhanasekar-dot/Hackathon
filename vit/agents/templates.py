"""Deterministic explanation templates (English, Tamil, Hindi).

Used when Qwen is unavailable or its output fails validation, so the app
always explains its findings. Wording follows the same guardrails as the Qwen
prompt: describe what was seen, say "may increase the risk of", never diagnose.
"""
from __future__ import annotations

SIDE = {
    "English": {"L": "left", "R": "right", "both": "both", "-": ""},
    "Hindi": {"L": "बायाँ", "R": "दायाँ", "both": "दोनों", "-": ""},
    "Tamil": {"L": "இடது", "R": "வலது", "both": "இரண்டு", "-": ""},
}

# flag id -> language -> (title, what was seen, why it matters, what good looks like)
FLAGS = {
    "dynamic_knee_valgus": {
        "English": ("Knee caving in", "Your knee drifts inward as you bend.",
                    "That twists the knee, a bit like bending a door hinge sideways, and may increase the risk of straining the ligaments inside it.",
                    "Keep your knees pointing over your toes."),
        "Hindi": ("घुटना अंदर मुड़ना", "झुकते समय आपका घुटना अंदर की ओर चला जाता है।",
                  "इससे घुटना मुड़ता है और अंदर के लिगामेंट पर खिंचाव का खतरा बढ़ सकता है।",
                  "घुटनों को पैर की उंगलियों की सीध में रखें।"),
        "Tamil": ("முழங்கால் உள்ளே வளைதல்", "குனியும்போது உங்கள் முழங்கால் உள்ளே நோக்கி நகர்கிறது.",
                  "இது முழங்காலை முறுக்குகிறது; உள்ளே உள்ள தசைநார்களில் காயம் ஏற்படும் அபாயத்தை அதிகரிக்கலாம்.",
                  "முழங்கால்கள் கால் விரல்களின் நேர் கோட்டில் இருக்கட்டும்."),
    },
    "stiff_landing": {
        "English": ("Stiff landing", "Your knees are almost straight when your feet touch the ground.",
                    "Landing with straight legs is like dropping a box without cushioning; the force goes straight into the knees and may increase injury risk.",
                    "Land with your knees already bent, softly and quietly."),
        "Hindi": ("सख्त लैंडिंग", "पैर ज़मीन छूते समय आपके घुटने लगभग सीधे होते हैं।",
                  "सीधे पैरों से उतरने पर झटका सीधे घुटनों में जाता है, जिससे चोट का खतरा बढ़ सकता है।",
                  "घुटने मोड़कर, धीरे और शांति से उतरें।"),
        "Tamil": ("கடினமான தரையிறக்கம்", "கால் தரையைத் தொடும்போது உங்கள் முழங்கால்கள் கிட்டத்தட்ட நேராக உள்ளன.",
                  "நேரான கால்களுடன் இறங்கினால் அதிர்ச்சி நேரடியாக முழங்காலுக்குச் செல்கிறது; இது காய அபாயத்தை அதிகரிக்கலாம்.",
                  "முழங்கால்களை மடக்கி, மென்மையாக, சத்தமில்லாமல் இறங்குங்கள்."),
    },
    "limited_knee_bend": {
        "English": ("Too little knee bend after landing", "After you land, your knees bend only a little.",
                    "Your legs are the shock absorbers; if they barely bend, the knees and back take more of the impact.",
                    "Sink into the landing: let your hips and knees bend like a spring."),
        "Hindi": ("लैंडिंग के बाद कम घुटना मोड़ना", "उतरने के बाद आपके घुटने बहुत कम मुड़ते हैं।",
                  "पैर झटका सोखने का काम करते हैं; कम मुड़ने पर घुटनों और कमर पर ज़्यादा भार पड़ता है।",
                  "उतरते समय कूल्हों और घुटनों को स्प्रिंग की तरह मोड़ें।"),
        "Tamil": ("இறங்கிய பின் குறைவான முழங்கால் மடிப்பு", "இறங்கிய பின் உங்கள் முழங்கால்கள் சிறிது மட்டுமே மடிகின்றன.",
                  "கால்கள் அதிர்ச்சியை உறிஞ்சுபவை; அவை குறைவாக மடிந்தால் முழங்கால் மற்றும் முதுகுக்கு அதிக சுமை.",
                  "இறங்கும்போது இடுப்பையும் முழங்காலையும் ஸ்பிரிங் போல மடக்குங்கள்."),
    },
    "upright_trunk_landing": {
        "English": ("Upright trunk on landing", "Your upper body stays very upright when you land.",
                    "Without a small forward lean, the thigh muscles at the front do most of the work and the knee takes more load.",
                    "Land with your chest slightly over your knees and hips pushed back."),
        "Hindi": ("लैंडिंग पर बहुत सीधा शरीर", "उतरते समय आपका ऊपरी शरीर बिल्कुल सीधा रहता है।",
                  "थोड़ा आगे झुके बिना घुटने पर ज़्यादा भार पड़ता है।",
                  "उतरते समय छाती थोड़ी घुटनों के ऊपर और कूल्हे पीछे रखें।"),
        "Tamil": ("இறங்கும்போது நேரான உடல்", "இறங்கும்போது உங்கள் மேல் உடல் மிகவும் நேராக உள்ளது.",
                  "சற்று முன்னோக்கி சாயாவிட்டால் முழங்காலுக்கு அதிக சுமை ஏற்படுகிறது.",
                  "இறங்கும்போது மார்பை முழங்காலுக்கு சற்று மேலே, இடுப்பை பின்னால் வையுங்கள்."),
    },
    "lateral_trunk_lean": {
        "English": ("Trunk leaning to one side", "Your upper body tips to one side.",
                    "Leaning shifts your weight onto one leg, which may increase stress on that knee and hip.",
                    "Keep your chest centred over your hips."),
        "Hindi": ("शरीर एक तरफ झुकना", "आपका ऊपरी शरीर एक तरफ झुक जाता है।",
                  "झुकने से वज़न एक पैर पर चला जाता है, जिससे उस घुटने और कूल्हे पर दबाव बढ़ सकता है।",
                  "छाती को कूल्हों के ठीक ऊपर बीच में रखें।"),
        "Tamil": ("உடல் ஒரு பக்கம் சாய்தல்", "உங்கள் மேல் உடல் ஒரு பக்கம் சாய்கிறது.",
                  "சாய்வதால் எடை ஒரு காலில் விழுகிறது; அந்த முழங்கால் மற்றும் இடுப்பில் அழுத்தம் அதிகரிக்கலாம்.",
                  "மார்பை இடுப்புக்கு நேர் மேலே நடுவில் வையுங்கள்."),
    },
    "pelvic_drop": {
        "English": ("Hip dropping on one side", "One side of your pelvis drops lower than the other.",
                    "This usually means the side hip muscles are not holding the pelvis level, which may load the knee and lower back unevenly.",
                    "Keep your belt line level, like a tray you do not want to spill."),
        "Hindi": ("एक तरफ कूल्हा गिरना", "आपकी कमर का एक हिस्सा दूसरे से नीचे गिरता है।",
                  "इसका मतलब है कि कूल्हे की बगल की मांसपेशियाँ कमर को बराबर नहीं रख पा रहीं, जिससे घुटने और कमर पर असमान भार पड़ सकता है।",
                  "अपनी बेल्ट लाइन को सीधी ट्रे की तरह बराबर रखें।"),
        "Tamil": ("ஒரு பக்க இடுப்பு இறங்குதல்", "உங்கள் இடுப்பின் ஒரு பக்கம் மற்றதை விட கீழே இறங்குகிறது.",
                  "பக்க இடுப்பு தசைகள் இடுப்பை சமமாக வைக்கவில்லை; இது முழங்கால் மற்றும் கீழ் முதுகில் சமமற்ற சுமையை ஏற்படுத்தலாம்.",
                  "பெல்ட் கோட்டை ஒரு தட்டு போல சமமாக வையுங்கள்."),
    },
    "hip_shift": {
        "English": ("Hips shifting to one side", "Your hips slide to one side as you squat.",
                    "You are probably loading one leg more than the other, which can overload that side over time.",
                    "Keep your weight even on both feet and your hips centred."),
        "Hindi": ("कूल्हे एक तरफ खिसकना", "स्क्वाट करते समय आपके कूल्हे एक तरफ खिसकते हैं।",
                  "शायद आप एक पैर पर ज़्यादा भार डाल रहे हैं, जिससे समय के साथ उस तरफ ज़्यादा दबाव हो सकता है।",
                  "दोनों पैरों पर बराबर वज़न रखें और कूल्हे बीच में रखें।"),
        "Tamil": ("இடுப்பு ஒரு பக்கம் நகர்தல்", "ஸ்குவாட் செய்யும்போது உங்கள் இடுப்பு ஒரு பக்கம் நகர்கிறது.",
                  "ஒரு காலில் அதிக எடை போடுகிறீர்கள்; காலப்போக்கில் அந்த பக்கத்தில் அதிக சுமை ஏற்படலாம்.",
                  "இரண்டு கால்களிலும் சம எடை வையுங்கள், இடுப்பு நடுவில் இருக்கட்டும்."),
    },
    "heel_lift": {
        "English": ("Heels lifting", "Your heels come off the floor during the squat.",
                    "That pushes your weight onto your toes and knees, often because the ankles or calves are stiff.",
                    "Keep your whole foot on the floor, pressing through the heels."),
        "Hindi": ("एड़ी उठना", "स्क्वाट करते समय आपकी एड़ियाँ ज़मीन से उठ जाती हैं।",
                  "इससे वज़न पंजों और घुटनों पर आ जाता है, अक्सर टखने या पिंडली की जकड़न के कारण।",
                  "पूरा पैर ज़मीन पर रखें और एड़ियों से दबाएँ।"),
        "Tamil": ("குதிகால் உயர்தல்", "ஸ்குவாட் செய்யும்போது உங்கள் குதிகால் தரையிலிருந்து உயர்கிறது.",
                  "இதனால் எடை கால் விரல்களுக்கும் முழங்காலுக்கும் செல்கிறது; பெரும்பாலும் கணுக்கால் இறுக்கம் காரணம்.",
                  "முழு பாதமும் தரையில் இருக்கட்டும், குதிகால் வழியாக அழுத்துங்கள்."),
    },
    "excessive_forward_lean": {
        "English": ("Chest falling forward", "Your chest drops much further forward than your shins.",
                    "That puts extra load on your lower back.",
                    "Keep your chest proud so your back and shins stay roughly parallel."),
        "Hindi": ("छाती बहुत आगे झुकना", "आपकी छाती पिंडलियों से बहुत ज़्यादा आगे झुकती है।",
                  "इससे कमर के निचले हिस्से पर ज़्यादा भार पड़ता है।",
                  "छाती ऊपर रखें ताकि पीठ और पिंडलियाँ लगभग समानांतर रहें।"),
        "Tamil": ("மார்பு முன்னோக்கி விழுதல்", "உங்கள் மார்பு கால் முன்னெலும்பை விட மிக அதிகமாக முன்னோக்கி சாய்கிறது.",
                  "இது கீழ் முதுகில் கூடுதல் சுமையை ஏற்படுத்துகிறது.",
                  "மார்பை உயர்த்தி வையுங்கள்; முதுகும் கால் முன்னெலும்பும் கிட்டத்தட்ட இணையாக இருக்கட்டும்."),
    },
    "insufficient_depth": {
        "English": ("Squat not deep enough", "You stop the squat well above a comfortable depth.",
                    "This is lower risk on its own but limits how much your hips and legs get stronger.",
                    "Aim for thighs close to parallel with the floor, as far as is comfortable."),
        "Hindi": ("स्क्वाट पर्याप्त गहरा नहीं", "आप स्क्वाट आरामदायक गहराई से काफ़ी ऊपर रोक देते हैं।",
                  "यह अपने आप में कम जोखिम है, पर इससे कूल्हों और पैरों की ताकत कम बढ़ती है।",
                  "जितना आराम से हो सके, जांघों को ज़मीन के समानांतर तक ले जाएँ।"),
        "Tamil": ("ஸ்குவாட் போதுமான ஆழம் இல்லை", "நீங்கள் வசதியான ஆழத்திற்கு மேலேயே ஸ்குவாட்டை நிறுத்துகிறீர்கள்.",
                  "இது தனியாக குறைந்த அபாயம், ஆனால் இடுப்பு மற்றும் கால் வலிமை வளர்ச்சியை குறைக்கிறது.",
                  "வசதியாக முடிந்தவரை தொடைகள் தரைக்கு இணையாக வரட்டும்."),
    },
    "overstride": {
        "English": ("Overstriding", "Your foot lands far in front of your hips.",
                    "That acts like a brake on every step and may increase the load on your knees and shins.",
                    "Take slightly shorter, quicker steps so your feet land closer under your body."),
        "Hindi": ("बहुत लंबा कदम", "आपका पैर कूल्हों से काफ़ी आगे ज़मीन पर पड़ता है।",
                  "यह हर कदम पर ब्रेक जैसा काम करता है और घुटनों व पिंडलियों पर भार बढ़ा सकता है।",
                  "थोड़े छोटे और तेज़ कदम लें ताकि पैर शरीर के नीचे पड़ें।"),
        "Tamil": ("அதிக நீளமான அடி", "உங்கள் பாதம் இடுப்புக்கு மிக முன்னால் தரையில் படுகிறது.",
                  "இது ஒவ்வொரு அடியிலும் பிரேக் போல செயல்பட்டு முழங்கால் மற்றும் கால் முன்னெலும்பில் சுமையை அதிகரிக்கலாம்.",
                  "சற்று குறுகிய, வேகமான அடிகள் எடுங்கள்; பாதம் உடலுக்கு அருகில் கீழே படட்டும்."),
    },
    "low_cadence": {
        "English": ("Low step rate", "You take fairly few steps per minute.",
                    "Fewer, longer steps usually mean bigger impacts each time your foot lands.",
                    "Try a 5-10% higher step rate with a metronome."),
        "Hindi": ("कम कदम दर", "आप प्रति मिनट काफ़ी कम कदम लेते हैं।",
                  "कम और लंबे कदमों से हर बार ज़्यादा झटका लगता है।",
                  "मेट्रोनोम के साथ 5-10% ज़्यादा कदम दर आज़माएँ।"),
        "Tamil": ("குறைந்த அடி விகிதம்", "நிமிடத்திற்கு நீங்கள் குறைவான அடிகள் எடுக்கிறீர்கள்.",
                  "குறைவான, நீளமான அடிகள் ஒவ்வொரு முறையும் அதிக அதிர்ச்சியை ஏற்படுத்தும்.",
                  "மெட்ரோனோம் உதவியுடன் 5-10% அதிக அடி விகிதத்தை முயற்சிக்கவும்."),
    },
    "vertical_bounce": {
        "English": ("Too much bounce", "Your hips move up and down a lot with each step.",
                    "Energy goes into bouncing up instead of moving forward, and each landing is harder.",
                    "Run 'tall and quiet', as if under a low ceiling."),
        "Hindi": ("ज़्यादा उछाल", "हर कदम पर आपके कूल्हे बहुत ऊपर-नीचे होते हैं।",
                  "ऊर्जा आगे बढ़ने के बजाय ऊपर उछलने में जाती है और हर लैंडिंग ज़्यादा ज़ोरदार होती है।",
                  "ऐसे दौड़ें जैसे ऊपर नीची छत हो: सीधे और हल्के।"),
        "Tamil": ("அதிக துள்ளல்", "ஒவ்வொரு அடியிலும் உங்கள் இடுப்பு அதிகமாக மேலும் கீழும் நகர்கிறது.",
                  "ஆற்றல் முன்னோக்கி செல்லாமல் மேலே துள்ளுவதில் வீணாகிறது; ஒவ்வொரு தரையிறக்கமும் கடினமாகிறது.",
                  "தாழ்வான கூரைக்கு கீழ் ஓடுவது போல நேராக, மென்மையாக ஓடுங்கள்."),
    },
    "asymmetric_knee_valgus": {
        "English": ("One knee caves more than the other", "One knee moves inward clearly more than the other.",
                    "Uneven control means one leg takes more strain, which may increase injury risk on that side.",
                    "Train each leg on its own so both knees track the same way."),
        "Hindi": ("एक घुटना दूसरे से ज़्यादा अंदर", "एक घुटना दूसरे से साफ़ तौर पर ज़्यादा अंदर जाता है।",
                  "असमान नियंत्रण से एक पैर पर ज़्यादा खिंचाव पड़ता है, जिससे उस तरफ चोट का खतरा बढ़ सकता है।",
                  "हर पैर को अलग से ट्रेन करें ताकि दोनों घुटने एक जैसे चलें।"),
        "Tamil": ("ஒரு முழங்கால் மற்றதை விட அதிகம் உள்ளே வளைதல்", "ஒரு முழங்கால் மற்றதை விட தெளிவாக அதிகம் உள்ளே நகர்கிறது.",
                  "சமமற்ற கட்டுப்பாட்டால் ஒரு காலுக்கு அதிக சுமை; அந்த பக்கத்தில் காய அபாயம் அதிகரிக்கலாம்.",
                  "ஒவ்வொரு காலையும் தனியாக பயிற்சி செய்யுங்கள்; இரண்டு முழங்கால்களும் ஒரே மாதிரி நகரட்டும்."),
    },
    "uneven_landing_timing": {
        "English": ("Feet land at different times", "One foot touches down noticeably later than the other.",
                    "The first foot briefly takes all of the landing force.",
                    "Aim to land on both feet at the same moment."),
        "Hindi": ("पैर अलग-अलग समय पर उतरना", "एक पैर दूसरे से साफ़ तौर पर देर से ज़मीन छूता है।",
                  "पहला पैर थोड़ी देर के लिए पूरा झटका अकेले सहता है।",
                  "दोनों पैरों से एक साथ उतरने की कोशिश करें।"),
        "Tamil": ("பாதங்கள் வெவ்வேறு நேரத்தில் இறங்குதல்", "ஒரு பாதம் மற்றதை விட தாமதமாக தரையைத் தொடுகிறது.",
                  "முதல் பாதம் சிறிது நேரம் முழு அதிர்ச்சியையும் தனியாக ஏற்கிறது.",
                  "இரண்டு பாதங்களிலும் ஒரே நேரத்தில் இறங்க முயற்சிக்கவும்."),
    },
}

TEXT = {
    "English": {
        "summary": {"LOW": "Overall your movement looks good. Keep it up and re-test every few weeks.",
                    "MODERATE": "We saw a few patterns worth working on. They are common and usually improve with practice.",
                    "HIGH": "We saw patterns that may increase injury risk. The exercises below target them directly."},
        "none": "No risky patterns were found in this clip.",
        "seen": "Seen in reps",
        "pain": "You mentioned pain. Please see a physiotherapist or doctor before doing these exercises.",
        "disclaimer": "MoveSafe is a screening and coaching aid, not a diagnosis.",
        "skipped": "Not checked",
    },
    "Hindi": {
        "summary": {"LOW": "कुल मिलाकर आपकी मूवमेंट अच्छी है। ऐसे ही रखें और कुछ हफ़्तों में फिर से जाँचें।",
                    "MODERATE": "कुछ पैटर्न दिखे जिन पर काम करना अच्छा रहेगा। ये आम हैं और अभ्यास से सुधरते हैं।",
                    "HIGH": "कुछ पैटर्न दिखे जो चोट का खतरा बढ़ा सकते हैं। नीचे दिए व्यायाम इन्हीं पर काम करते हैं।"},
        "none": "इस क्लिप में कोई जोखिम भरा पैटर्न नहीं मिला।",
        "seen": "इन रेप्स में दिखा",
        "pain": "आपने दर्द बताया है। ये व्यायाम करने से पहले फ़िज़ियोथेरेपिस्ट या डॉक्टर से मिलें।",
        "disclaimer": "MoveSafe एक स्क्रीनिंग और कोचिंग सहायक है, निदान नहीं।",
        "skipped": "जाँच नहीं हुई",
    },
    "Tamil": {
        "summary": {"LOW": "மொத்தத்தில் உங்கள் இயக்கம் நன்றாக உள்ளது. இதைத் தொடருங்கள்; சில வாரங்களில் மீண்டும் சோதியுங்கள்.",
                    "MODERATE": "சில பழக்கங்களில் முன்னேற்றம் தேவை. இவை பொதுவானவை, பயிற்சியால் மேம்படும்.",
                    "HIGH": "காய அபாயத்தை அதிகரிக்கக்கூடிய பழக்கங்கள் தெரிகின்றன. கீழே உள்ள பயிற்சிகள் இவற்றையே இலக்காகக் கொண்டவை."},
        "none": "இந்த கிளிப்பில் அபாயமான பழக்கம் எதுவும் இல்லை.",
        "seen": "இந்த முறைகளில் தெரிந்தது",
        "pain": "வலி இருப்பதாகக் கூறினீர்கள். இந்தப் பயிற்சிகளுக்கு முன் பிசியோதெரபிஸ்ட் அல்லது மருத்துவரை அணுகவும்.",
        "disclaimer": "MoveSafe ஒரு திரையிடல் மற்றும் பயிற்சி உதவி மட்டுமே, நோயறிதல் அல்ல.",
        "skipped": "சோதிக்கப்படவில்லை",
    },
}


def lang_key(lang: str) -> str:
    return lang if lang in TEXT else "English"


def explain_flag(flag: dict, lang: str = "English") -> dict:
    lk = lang_key(lang)
    title, what, why, good = FLAGS.get(flag["id"], {}).get(lk) or FLAGS.get(flag["id"], {}).get("English") or (
        flag.get("label", flag["id"]), "", "", "")
    side = SIDE[lk].get(flag.get("side", "-"), "")
    return {"id": flag["id"], "side": flag.get("side", "-"),
            "title": f"{title} ({side})" if side else title,
            "text": " ".join(x for x in (what, why, good) if x),
            "evidence": f"{TEXT[lk]['seen']}: {', '.join(map(str, flag.get('reps', [])))} - {flag.get('value', '')}"}


def template_explanation(report: dict, lang: str = "English", pain: bool = False) -> dict:
    """Structured explanation: summary + one item per flag (+ physio advice)."""
    lk = lang_key(lang)
    items = [explain_flag(f, lk) for f in report.get("flags", [])]
    summary = TEXT[lk]["summary"][report.get("risk_level", "LOW")]
    if not items:
        summary = f"{TEXT[lk]['none']} {summary}"
    return {"summary": summary, "items": items, "pain_note": TEXT[lk]["pain"] if pain else None,
            "disclaimer": TEXT[lk]["disclaimer"], "source": "templates", "language": lk}
