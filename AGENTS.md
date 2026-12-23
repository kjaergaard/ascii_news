We want this project to stay easy to change as it grows.

Agents
- Always start a new agent for each task.
- Use multiple agents at the same time, splitting the task into independent parts.
- Give each agent a clear job, the files it may change, and tell it to read this file first.
- Never let two agents edit the same file at once. If parts depend on each other, run those in order.
- Only the main agent updates PROJECT.md.
- When the agents finish, check that their changes work together and run the tests.
- If you can't start agents, tell me instead of pretending.

Before editing
- Read this file, then the files involved.
- Search for every place that uses what you're changing.
- Tell me your plan, how you'll split it between agents, and which files it affects. Wait for my OK.
- If you haven't seen a file, open it or ask. Don't guess.

While editing
- Keep each change small.
- Reuse existing code before writing new code. Don't duplicate logic.
- Give each file one clear job. If a file passes about 300 lines, suggest how to split it.
- Don't rewrite or "tidy" unrelated code.

After editing
- Run the tests, or tell me exactly how to check the change. Add a test for new behaviour.
- Never claim something works if you haven't run it.
- Update PROJECT.md: what each file does, key decisions, and what's unfinished.
- Remind me to commit to Git.

If a fix fails twice, stop, explain what you know, and suggest another approach.
