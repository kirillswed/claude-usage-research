# Claude Usage Research

Hi, I'm Kirill. This is my personal research project about how people actually use Claude, built entirely on public data from the [Anthropic Economic Index](https://huggingface.co/datasets/Anthropic/EconomicIndex).

## Why I'm doing this

I have two goals.

1. **Use statistics to improve the personal experience of working with AI.** Averages say "Claude saves time". I want to know where it saves the most, who uses it less than you would expect, and where usage and benefit don't line up. Those gaps tell an individual user, and a product team, where the experience can get better.
2. **Learn data analytics by doing it properly.** Every study goes through the full cycle: a clear question, public data, honest statistics with uncertainty, robustness checks, and a short paper that anyone can reproduce.

## Studies

| # | Study | Paper | Main finding |
|---|-------|-------|--------------|
| 01 | [Where Claude use deviates from expectation](01-claude-usage-deviations/) | [PDF](01-claude-usage-deviations/paper/claude-usage-deviations.pdf) · [Word](01-claude-usage-deviations/paper/claude-usage-deviations.docx) | Usage follows how well a task fits a chat assistant, not how much time Claude is estimated to save. Most of the cross-country gap in estimated speed-up is explained by what people use Claude for. |

## Follow along

I'm writing about my path toward working at Anthropic in my Telegram channel: **[t.me/anthropic_kirillswed](https://t.me/anthropic_kirillswed)**.

## How this was made

The questions and the direction are mine. I used Claude to help write the analysis code and draft the papers. Every number comes from the scripts in this repository, so you can check all of it yourself.

## Data and license

Data: Anthropic Economic Index, released by Anthropic under CC-BY. Downloaded files are not stored in this repository; each study has a script that fetches them.
