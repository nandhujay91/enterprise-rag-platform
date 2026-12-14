SELECT
    chunk_id,
    document_name,
    content
FROM document_chunks
WHERE chunk_id IN (
    'refunds.html_1',
    'refunds.html_2',
    'returns_policy.html_1',
    'returns_policy.html_2',
    'returns_policy.html_9',
    'returns_policy.html_10',
    'returns_policy.html_12',
    'manage_payment_methods.html_1',
    'manage_payment_methods.html_2'
)
ORDER BY document_name, chunk_id;