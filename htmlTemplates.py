import base64
from pathlib import Path

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"


def _avatar_data_uri(filename: str, fallback: str) -> str:
    """Embed a local avatar from ``assets/`` as a data URI.

    Falls back to the old remote URL if the local file is missing.
    """
    path = _ASSETS_DIR / filename
    try:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        return fallback
    mime = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".svg": "image/svg+xml",
    }.get(path.suffix.lower(), "image/png")
    return f"data:{mime};base64,{encoded}"


BOT_AVATAR = _avatar_data_uri(
    "robot.png", "https://i.ibb.co/CVJr8Mz/bot-copy-2.png"
)
USER_AVATAR = _avatar_data_uri(
    "utilisateur.png", "https://i.ibb.co/mznpdvg/cat-copy.png"
)

css = """
<style>
.chat-message {
    padding: 1.5rem; border-radius: 0.5rem; margin-bottom: 1rem; display: flex
}
.chat-message.user {
    background-color: #2b313e
}
.chat-message.bot {
    background-color: #475063
}
.chat-message .avatar {
  width: 20%;
  max-width: 78px;
  aspect-ratio: 1 / 1;
  border-radius: 50%;
  background-size: cover;
  background-position: center;
  background-repeat: no-repeat;
}
.chat-message.bot .avatar {
  background-image: url("{{BOT_AVATAR}}");
}
.chat-message.user .avatar {
  background-image: url("{{USER_AVATAR}}");
}
.chat-message .message {
  width: 80%;
  padding: 0 1.5rem;
  color: #fff;
}
</style>
""".replace("{{BOT_AVATAR}}", BOT_AVATAR).replace("{{USER_AVATAR}}", USER_AVATAR)
bot_template = """
<div class="chat-message bot">
    <div class="avatar" role="img" aria-label="Chatbot"></div>
    <div class="message">{{MSG}}</div>
</div>
"""

user_template = """
<div class="chat-message user">
    <div class="avatar" role="img" aria-label="Utilisateur"></div>
    <div class="message">{{MSG}}</div>
</div>
"""
