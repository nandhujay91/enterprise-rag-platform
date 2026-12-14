
from src.vectordb.vector_store import search_keyword_chunks


# ==================================================
# KEYWORD SEARCH DIAGNOSTIC
# ==================================================

TEST_QUERIES = [
    "How do I get my money back after returning an order?",
    "Refund after return processing time and refund status",
    "refund return",
    "refund status",
]


# ==================================================
# RUN TESTS
# ==================================================

def test_keyword_search():

    print("\nPOSTGRESQL KEYWORD SEARCH DIAGNOSTIC")
    print("=" * 70)

    for question in TEST_QUERIES:

        print("\nQuestion:")
        print(question)

        results = search_keyword_chunks(
            question=question,
            top_k=10,
        )

        print(f"\nMatching chunks: {len(results)}")

        for rank, chunk in enumerate(results, start=1):

            print(
                f"{rank}. {chunk['chunk_id']} "
                f"| Score: {chunk['keyword_rank_score']:.4f}"
            )

        if not results:
            print("No matching chunks found.")


if __name__ == "__main__":
    test_keyword_search()
