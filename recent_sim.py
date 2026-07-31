from prompt_template import POST_PROMPT_TEMPLATE, REPLY_PROMPT_TEMPLATE

def build_post_prompt(agent_row):
    return POST_PROMPT_TEMPLATE.format(
        persona=agent_row["persona"],
        tone=agent_row["tone"],
        interests=agent_row["interests"],
        reply_style=agent_row["reply_style"]
    )

def build_reply_prompt(agent_row, parent_text):
    return REPLY_PROMPT_TEMPLATE.format(
        persona=agent_row["persona"],
        tone=agent_row["tone"],
        interests=agent_row["interests"],
        reply_style=agent_row["reply_style"],
        parent_text=parent_text
    )