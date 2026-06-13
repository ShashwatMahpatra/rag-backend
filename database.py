import os
from supabase import create_client, Client
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

# Initialize Supabase client
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)


def create_user(name: str) -> dict:
    """
    Creates a new user in the database.
    Returns the created user with their ID.
    """
    try:
        result = supabase.table("users").insert({
            "name": name,
        }).execute()

        if result.data:
            print(f"User created: {name} with ID {result.data[0]['id']}")
            return result.data[0]
        return None
    except Exception as e:
        print(f"Error creating user: {e}")
        return None


def save_question(user_id: str, user_name: str, question: str, answer: str, sources: list) -> dict:
    """
    Saves a question + answer to the database.
    """
    try:
        result = supabase.table("questions").insert({
            "user_id": user_id,
            "user_name": user_name,
            "question": question,
            "answer": answer,
            "sources": sources,
        }).execute()

        if result.data:
            print(f"Question saved for user: {user_name}")
            return result.data[0]
        return None
    except Exception as e:
        print(f"Error saving question: {e}")
        return None


def get_user_history(user_id: str) -> list:
    """
    Fetches all questions asked by a specific user.
    """
    try:
        result = supabase.table("questions")\
            .select("*")\
            .eq("user_id", user_id)\
            .order("created_at", desc=False)\
            .execute()

        return result.data if result.data else []
    except Exception as e:
        print(f"Error fetching history: {e}")
        return []


def get_all_history() -> list:
    """
    Fetches all questions from all users.
    Useful for admin view.
    """
    try:
        result = supabase.table("questions")\
            .select("*")\
            .order("created_at", desc=False)\
            .execute()

        return result.data if result.data else []
    except Exception as e:
        print(f"Error fetching all history: {e}")
        return []


# Test block
if __name__ == "__main__":
    print("Testing database connection...")

    # Create a test user
    user = create_user("Test User")
    if user:
        print(f"✅ User created: {user}")

        # Save a test question
        q = save_question(
            user_id=user["id"],
            user_name=user["name"],
            question="What is domain adaptation?",
            answer="Domain adaptation is the process of...",
            sources=["1505.07818v4.pdf"]
        )
        print(f"✅ Question saved: {q}")

        # Fetch history
        history = get_user_history(user["id"])
        print(f"✅ History fetched: {len(history)} questions")
    else:
        print("❌ Failed to create user")