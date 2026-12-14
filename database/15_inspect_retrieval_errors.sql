
SELECT
    chunk_id,
    document_name,
    content
FROM document_chunks
WHERE chunk_id IN (
    'returns_policy.html_2',
    'returns_policy.html_3',
    'returns_policy.html_9',
    'returns_policy.html_10',
    'returns_policy.html_12',
    'late_deliveries.html_1',
    'late_deliveries.html_2',
    'tracking_package.html_1',
    'tracking_package.html_2',
    'manage_payment_methods.html_2'
)
ORDER BY chunk_id;
