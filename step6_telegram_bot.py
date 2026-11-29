import os
import asyncio
import logging
from dotenv import load_dotenv
from google import genai
from google.genai import types
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters

from step5_unified_agent import unified_app, index_knowledge_base

load_dotenv()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not TELEGRAM_TOKEN or not GEMINI_API_KEY:
    raise ValueError("TELEGRAM_BOT_TOKEN or GEMINI_API_KEY missing in .env")

gemini_client = genai.Client(api_key=GEMINI_API_KEY)

logging.basicConfig(format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=logging.INFO)

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg:
        return
    welcome_text = (
        "ሰላም! እንኳን ወደ ኢትዮጵያ AI ቢዝነስ ረዳት በደህና መጡ።\n\n"
        "የሚከተሉትን ማድረግ ይችላሉ፡-\n"
        "1️⃣ **በጽሁፍ ወይም በድምፅ (Voice Note)** ጥያቄ መጠየቅ\n"
        "2️⃣ **የቀጥታ የምንዛሬ ተመን እና ታክስ** ማስላት\n"
        "3️⃣ **PDF ሰነድ** እዚህ በመላክ ስለ ሰነዱ ጥያቄ መጠየቅ"
    )
    await msg.reply_text(welcome_text, parse_mode="Markdown")

async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg or not msg.text:
        return

    user_text = msg.text.strip()
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)

    try:
        result = await asyncio.to_thread(
            unified_app.invoke,
            {"user_query": user_text, "route": "GENERAL_CHAT", "final_answer": ""},
        )
        reply = result.get("final_answer", "ይቅርታ፣ መልስ ማዘጋጀት አልቻልኩም።")
    except Exception as e:
        logging.error(f"Text agent error: {e}")
        reply = "ይቅርታ፣ ጊዜያዊ የቴክኒክ ችግር አጋጥሟል። እባክዎ ትንሽ ቆይተው እንደገና ይሞክሩ።"

    for i in range(0, len(reply), 4000):
        await msg.reply_text(reply[i : i + 4000])

async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg or not msg.voice:
        return

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
    try:
        voice_file = await context.bot.get_file(msg.voice.file_id)
        audio_bytes = bytes(await voice_file.download_as_bytearray())

        def transcribe_and_ask():
            transcription = gemini_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type="audio/ogg"),
                    "Transcribe this voice message accurately in the original spoken language (Amharic or English). Output ONLY the transcription.",
                ],
            )
            spoken_text = transcription.text.strip()
            result = unified_app.invoke({"user_query": spoken_text, "route": "GENERAL_CHAT", "final_answer": ""})
            return spoken_text, result.get("final_answer", "")

        spoken_text, reply = await asyncio.to_thread(transcribe_and_ask)
        full_response = f"🎙 *የተሰማው ጥያቄ:* {spoken_text}\n\n{reply}"
        for i in range(0, len(full_response), 4000):
            await msg.reply_text(full_response[i : i + 4000], parse_mode="Markdown")
    except Exception as e:
        logging.error(f"Voice error: {e}")
        await msg.reply_text("ይቅርታ፣ የድምፅ መልዕክቱን መረዳት አልተቻለም። እባክዎ እንደገና ይሞክሩ።")

async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg or not msg.document:
        return

    doc = msg.document
    if not doc.file_name.lower().endswith((".pdf", ".txt")):
        await msg.reply_text("እባክዎ `.pdf` ወይም `.txt` ፋይል ብቻ ይላኩ።")
        return

    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)
    try:
        os.makedirs("docs", exist_ok=True)
        save_path = os.path.join("docs", doc.file_name)
        tg_file = await context.bot.get_file(doc.file_id)
        await tg_file.download_to_drive(save_path)

        await asyncio.to_thread(index_knowledge_base)
        await msg.reply_text(f"✅ **{doc.file_name}** በተሳካ ሁኔታ ተነቧል! አሁን ስለዚህ ሰነድ ማንኛውንም ጥያቄ መጠየቅ ይችላሉ።", parse_mode="Markdown")
    except Exception as e:
        logging.error(f"Document upload error: {e}")
        await msg.reply_text("ይቅርታ፣ ፋይሉን በማንበብ ላይ ችግር አጋጥሟል።")

if __name__ == "__main__":
    print("🤖 Telegram Bot (Text + Voice + PDF) እየተነሳ ነው...")
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))
    app.add_handler(MessageHandler(filters.Document.ALL, handle_document))

    app.run_polling(drop_pending_updates=True)
