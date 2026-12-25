import tempfile
import unittest
from pathlib import Path

from app.conversations.store import ConversationStore


class ConversationStoreTests(unittest.TestCase):
    def test_saves_and_reloads_chat_history(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "conversations.sqlite3"
            store = ConversationStore(None, database_path)
            store.initialize()
            conversation_id = store.save_exchange(
                None,
                "  What happened in June?  ",
                "The project launched.",
                [{"text": "Launch notes", "score": 0.9, "metadata": {}}],
            )
            store.save_exchange(
                conversation_id,
                "What was the budget?",
                "The budget was $10.",
                [],
            )
            store.close()

            reopened = ConversationStore(None, database_path)
            try:
                reopened.initialize()
                conversation = reopened.get_conversation(conversation_id)
                self.assertEqual(conversation["title"], "What happened in June?")
                self.assertEqual(
                    [message["role"] for message in conversation["messages"]],
                    ["user", "assistant", "user", "assistant"],
                )
                self.assertEqual(
                    conversation["messages"][1]["sources"][0]["text"],
                    "Launch notes",
                )
                self.assertEqual(
                    [message["content"] for message in reopened.get_messages(
                        conversation_id, limit=2
                    )],
                    ["What was the budget?", "The budget was $10."],
                )
                renamed = reopened.rename_conversation(
                    conversation_id, "June launch notes"
                )
                self.assertEqual(renamed["title"], "June launch notes")
                self.assertEqual(
                    reopened.get_conversation(conversation_id)["title"],
                    "June launch notes",
                )
                reopened.delete_conversation(conversation_id)
                self.assertEqual(reopened.list_conversations(10, 0), [])
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
