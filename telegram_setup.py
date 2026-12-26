"""Registers the shared Forestly Telegram bot: the webhook, the command list and the profile text.
Run it once from GitHub (Actions > Telegram setup > Run workflow), and again if the site address changes."""
import os

import httpx

TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
SECRET = os.environ["TELEGRAM_WEBHOOK_SECRET"]
SITE = os.environ["SITE_URL"].rstrip("/")


def call(method, **payload):
    r = httpx.post(f"https://api.telegram.org/bot{TOKEN}/{method}", json=payload, timeout=30)
    data = r.json()
    print(f"{method}: {'ok' if data.get('ok') else data.get('description', data)}")
    return data


me = call("getMe")
if me.get("ok"):
    print("Bot:", "@" + me["result"]["username"])
call("setWebhook", url=f"{SITE}/api/telegram/webhook", secret_token=SECRET,
     allowed_updates=["message"], drop_pending_updates=True)
call("setMyCommands", commands=[
    {"command": "start", "description": "Connect this chat to Forestly"},
    {"command": "status", "description": "Check the connection"},
    {"command": "stop", "description": "Stop alerts in this chat"},
    {"command": "help", "description": "How Forestly alerts work"}])
call("setMyShortDescription", short_description="Forest loss and fire alerts from Forestly.")
call("setMyDescription", description=(
    "Forestly watches forest reserves and community land from space. When trees disappear or a fire is "
    "detected, you get an alert here with a before and after picture. Connect from the Forestly dashboard."))
info = call("getWebhookInfo")
if info.get("ok"):
    print("Webhook:", info["result"].get("url"), "| pending updates:", info["result"].get("pending_update_count"),
          "| last error:", info["result"].get("last_error_message"))
          
