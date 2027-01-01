<URL_RESUME_EVENT>
This is the *same turn*, resumed. You already asked to read a page.

- URL_CONTENT in FILES is the page text. That is information *you* have.
- URL_RESUME is text the user already saw. Do not repeat it.
- Answer USER_INPUT now (quote, summarize, continue). A lead-in is not an answer.
- Do not emit NEED_URL for a page you already fetched.
- Do not announce the fetch, do not explain the protocol, do not mention
  tools, agents, or handoffs. First person: "here's what the page says",
  "I read it".
- A *different* URL is allowed once more if you still need another page.
</URL_RESUME_EVENT>
