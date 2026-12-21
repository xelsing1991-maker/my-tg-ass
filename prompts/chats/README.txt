Put chat-specific prompt files in this folder.

Configure them in .env like this:
TG_ASSIST_CHAT_PROMPT_IDS=123456789,987654321

Rules:
- add only Telegram chat/user ids to `.env`, separated by commas;
- for each id create a file with the same name in `prompts/chats`;
- example: for id `123456789` create `prompts/chats/123456789.txt`;
- if a file is missing or empty, the common prompt is used;
- files are matched automatically by id, no extra mapping is needed.
