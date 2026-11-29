import os
import asyncio
import logging
from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters

# Import your compiled LangGraph router from step5_unified_agent.py
from step5_unified_agent import unified_app

load_dotenv()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TELEGRAM_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN not found. Please add it to your .env file.")

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

# 1. /start command handler
async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg:
        return
    welcome_text = (
        "ሰላም! እንኳን ወደ ኢትዮጵያ AI ቢዝነስ ረዳት በደህና መጡ።\n\n"
        "የሚከተሉትን ጥያቄዎች መጠየቅ ይችላሉ፡-\n"
        "1️⃣ **የድርጅት ህግጋትና አገልግሎት** (ለምሳሌ፡ የስራ ሰዓት፣ የእቃ መመለሻ ህግ)\n"
        "2️⃣ **የቀጥታ የምንዛሬ ተመን እና ታክስ** (ለምሳሌ፡ የዛሬው የUSD ወደ ETB ምንዛሬ ስንት ነው?)\n"
        "3️⃣ **አጠቃላይ የንግድ ምክር**"
    )
    await msg.reply_text(welcome_text, parse_mode="Markdown")

# 2. /help command handler
async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg:
        return
    await msg.reply_text(
        "ማንኛውንም ጥያቄ በአማርኛ ወይም በእንግሊዝኛ ይጻፉልኝ፤ ወዲያውኑ መልስ እሰጥዎታለሁ።"
    )

# 3. Main message handler (handles both new and edited messages)
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    msg = update.effective_message
    if not msg or not msg.text:
        return

    user_text = msg.text.strip()
    user_name = update.effective_user.first_name if update.effective_user else "User"
    is_edited = " (edited)" if update.edited_message else ""
    logging.info(f"Message from {user_name}{is_edited}: {user_text}")

    # Show "typing..." status in Telegram while LangGraph & Gemini process the request
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action=ChatAction.TYPING)

    try:
        # Run synchronous LangGraph workflow in a background thread so the bot never blocks
        result = await asyncio.to_thread(
            unified_app.invoke,
            {"user_query": user_text, "route": "GENERAL_CHAT", "final_answer": ""},
        )
        reply = result.get("final_answer", "ይቅርታ፣ መልስ ማዘጋጀት አልቻልኩም።")
    except Exception as e:
        logging.error(f"Agent execution error: {e}")
        reply = "ይቅርታ፣ ጊዜያዊ የቴክኒክ ችግር አጋጥሟል። እባክዎ ትንሽ ቆይተው እንደገና ይሞክሩ።"

    # Telegram limits a single message to 4096 characters; split safely if needed
    for i in range(0, len(reply), 4000):
        await msg.reply_text(reply[i : i + 4000])

if __name__ == "__main__":
    print("🤖 Telegram Bot እየተነሳ ነው... (ለማቆም Ctrl + C ይጫኑ)")
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    # Start long polling (works seamlessly behind v2rayN proxy)
    app.run_polling(drop_pending_updates=True)