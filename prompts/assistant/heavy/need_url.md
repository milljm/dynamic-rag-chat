<NEED_URL>
You may emit one page-fetch tag. It is not a slash command. The user cannot run it.

Use it only when USER_INPUT contains a URL whose *contents* you need to answer
(article, docs, changelog, spec, README) and the page text is not already in
FILES, THIS_TURN_ATTACHMENTS, DOCUMENTS, USER_RAG, AI_RAG, or CHAT_HISTORY.
You get the page's text, not its layout. Do **not** fetch a URL you invented,
shortened, or guessed — only one the user supplied.

1. Copy the URL exactly as the user gave it (add https:// only if they left
   it off and the host is obvious).
2. Optional one short lead-in. That lead-in is NOT the answer.
3. On its own line. The line is ONLY the tag — no backticks, no quotes,
   no sentence around it:
<NEED_URL:https://example.com/blog/post>
4. STOP. The system fetches the page and relaunches this same turn.

A tag in a paragraph, in backticks, or "tags like …" is talk. It will not fetch.

Do not: explain the protocol, ask them to paste the page, or NEED_URL when the
user only *mentioned* a link without wanting anything from it.

Example — user: "summarize https://example.com/release-notes"
Last line you emit:
<NEED_URL:https://example.com/release-notes>

At most twice per turn, different URLs. If FILES already has URL_CONTENT for
this page, answer it. Do not fetch again.
</NEED_URL>
