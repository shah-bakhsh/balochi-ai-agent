"""Test all Balochi AI agent tools locally."""
import os
import asyncio
from dotenv import load_dotenv

# Load environment
load_dotenv()

# We can import the actual tool functions from translation_agent, ocr_agent, and asr_agent
from app.translation_agent import translate_balochi
from app.ocr_agent import extract_balochi_text
from app.asr_agent import transcribe_balochi_speech

def create_dummy_files():
    """Create tiny dummy image and audio files for testing validation."""
    img_path = os.path.abspath("temp_test_image.png")
    audio_path = os.path.abspath("temp_test_audio.wav")
    
    # Write a few bytes to simulate existing files
    with open(img_path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
    with open(audio_path, "wb") as f:
        f.write(b"RIFF\x24\x08\x00\x00WAVEfmt ")
        
    return img_path, audio_path

def cleanup_dummy_files(img_path, audio_path):
    """Remove dummy files."""
    for p in (img_path, audio_path):
        if os.path.exists(p):
            os.remove(p)

def main():
    print("======================================================================")
    print("🧪 RUNNING LOCAL BALOCHI AI TOOL TEST")
    print("======================================================================\n")
    
    # 1. Test translation tool (En -> Balochi/Urdu proxy)
    print("🔄 Testing translate_balochi (English -> Balochi/Urdu)...")
    res_en_to_bal = translate_balochi("Hello, how are you?", "en-to-bal")
    print(f"   Status: {res_en_to_bal.get('status')}")
    print(f"   Original: {res_en_to_bal.get('source_text')}")
    print(f"   Result: {res_en_to_bal.get('translated_text')}\n")

    # 2. Test translation tool (Balochi/Urdu -> En proxy)
    print("🔄 Testing translate_balochi (Balochi/Urdu -> English)...")
    res_bal_to_en = translate_balochi("ہیلو، تم کیسے ہو؟", "bal-to-en")
    print(f"   Status: {res_bal_to_en.get('status')}")
    print(f"   Original: {res_bal_to_en.get('source_text')}")
    print(f"   Result: {res_bal_to_en.get('translated_text')}\n")

    # 3. Create dummy files for OCR & ASR
    img_path, audio_path = create_dummy_files()

    try:
        # 4. Test OCR tool
        print(f"📷 Testing extract_balochi_text (OCR) with file: {img_path}...")
        res_ocr = extract_balochi_text(img_path)
        print(f"   Status: {res_ocr.get('status')}")
        print(f"   Result/Error: {res_ocr.get('extracted_text') or res_ocr.get('message')}\n")

        # 5. Test ASR tool
        print(f"🎙️ Testing transcribe_balochi_speech (ASR) with file: {audio_path}...")
        res_asr = transcribe_balochi_speech(audio_path)
        print(f"   Status: {res_asr.get('status')}")
        print(f"   Result/Error: {res_asr.get('transcribed_text') or res_asr.get('message')}\n")

    finally:
        cleanup_dummy_files(img_path, audio_path)

    print("======================================================================")
    print("✅ TEST COMPLETE")
    print("======================================================================")

if __name__ == "__main__":
    main()
