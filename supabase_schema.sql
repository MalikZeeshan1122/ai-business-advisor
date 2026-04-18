-- Enable the pgvector extension to work with embedding vectors
create extension if not exists vector;

-- Create a table to store your documents
create table if not exists credit_documents (
  id text primary key,
  content text,
  metadata jsonb,
  embedding vector(384) -- 384 dimensions for all-MiniLM-L6-v2
);

-- Create a function to search for documents
create or replace function match_credit_documents (
  query_embedding vector(384),
  match_threshold float,
  match_count int,
  filter_home text default null,
  filter_intent text default null
) returns table (
  id text,
  content text,
  metadata jsonb,
  similarity float
)
language sql stable
as $$
  select
    credit_documents.id,
    credit_documents.content,
    credit_documents.metadata,
    1 - (credit_documents.embedding <=> query_embedding) as similarity
  from credit_documents
  where 1 - (credit_documents.embedding <=> query_embedding) > match_threshold
    and (filter_home is null or (credit_documents.metadata->>'home') = filter_home)
    and (filter_intent is null or (credit_documents.metadata->>'intent') = filter_intent)
  order by credit_documents.embedding <=> query_embedding
  limit match_count;
$$;
