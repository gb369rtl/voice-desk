"""Policy answers come only from the help articles, and only from one that answers the question.

Voice agents have stated policies that do not exist (a bank's agent invented a fee waiver; Air Canada was held
to its chatbot's made-up refund policy). When no article answers the question, the agent says it does not know
and offers a person, instead of reading out the nearest article.
"""

from __future__ import annotations

import threading

import pytest

from voice_desk.agent import Agent
from voice_desk.desk import Desk
from voice_desk.policy import policy_llm


def search(question: str) -> list[str]:
    return [a["title"] for a in Desk().run("search_articles", {"query": question})["articles"]]


@pytest.mark.parametrize("question, title", [
    ("How do returns and refunds work?", "Returns"),
    ("Thanks, and how long do deliveries take?", "Delivery times"),
    ("It arrived damaged", "Damaged items"),
    ("Hi there, I wanted to ask about your returns policy please", "Returns"),
    ("Hang on, can I get a refund instead?", "Returns"),
    ("Okay, and how do returns work?", "Returns"),
])
def test_a_question_an_article_answers_finds_that_article(question, title):
    assert search(question) == [title]


@pytest.mark.parametrize("question", [
    "Do you price match?",
    "Can I pay in instalments?",
    "What's the warranty on an office chair?",
    "How do I change my delivery address?",  # shares "delivery" with an article, which does not answer it
    "Do you deliver on Sundays?",
])
def test_a_question_no_article_answers_finds_none(question):
    result = Desk().run("search_articles", {"query": question})
    assert result["articles"] == [] and "do not know" in result["note"]


def ask(question: str) -> tuple[str, list[dict]]:
    agent, spoken = Agent(policy_llm(), Desk()), []
    r = agent.respond(question, spoken.append, lambda *a: None, threading.Event())
    return "".join(spoken), r.tools


def test_the_agent_says_it_does_not_know_and_offers_a_person_rather_than_guess():
    said, tools = ask("Do you price match?")
    assert [t["tool"] for t in tools] == ["search_articles"] and tools[0]["result"]["articles"] == []
    assert "don't know" in said and "colleague?" in said
    assert not any(a in said for a in ("30 days", "working days", "free of charge"))  # no article read out


def test_the_agent_still_answers_from_the_article_that_matches():
    said, tools = ask("How do returns and refunds work?")
    assert [t["tool"] for t in tools] == ["search_articles"] and "30 days" in said and "don't know" not in said
