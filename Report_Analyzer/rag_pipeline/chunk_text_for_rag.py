import tiktoken
from lib2to3.pgen2.tokenize import tokenize
import time
import pandas as pd
from pathlib import Path

# Chunk Size and Overlap

chunk_size = 300
chunk_overlap = 50

tokenizer = tiktoken.get_encoding("cl100k_base")

file_path=Path("C:\\Users\\yashz\\Desktop\\YashPractice\\MSc Project\\YXZ1586\\Report_Analyzer\\data\\datasets\\Preprocessed_RAG__NHS_Dataset_v2.csv")
df_nhs =pd.read_csv(file_path)
# print(df_nhs['text'].head())
# print(df_nhs.shape)

file_path2=Path("C:\\Users\\yashz\\Desktop\\YashPractice\\MSc Project\\YXZ1586\\Report_Analyzer\\data\\datasets\\rag_train_data.csv")
df_pgd =pd.read_csv(file_path2)
#print(df_pgd.head())
# print(df_pgd.shape)

# combine check
df_nhs["source"] = "nhs"
df_pgd["source"] = "pgd"

df_all = pd.concat([df_nhs,df_pgd], ignore_index=True)
# print(df_all['text'])
#print(df_all.shape,df_all.columns)

# Token Chunking

def chunk_text(text,chunk_size,chunk_overlap):
    tokens = tokenizer.encode(text)
    #print(f"token -> {tokens}\n {len(tokens)}")
    #time.sleep(3)
    chunks = []
    for i in range(0,len(tokens),chunk_size-chunk_overlap):
        #print(f"i= {i}:{i+chunk_size},{chunk_size} - {chunk_overlap} = {chunk_size - chunk_overlap}")
        chunk = tokens[i:i + chunk_size] # i'th token
        #print(f"chunk -> {chunk}")
        #time.sleep(3)

        if chunk:
            chunks.append(tokenizer.decode(chunk))
            #print(chunks)
            #time.sleep(3)
    return chunks

chunked_records = []
chunk_index = 1
for _,row in df_all.iterrows():
    chunks = chunk_text(row["text"],chunk_size,chunk_overlap)
    for idx,chunk in enumerate(chunks):
        chunked_records.append(
            {
            "source": row["source"],
            "title": row["title"],
            "chunk_id": f"{row['title']}_chunk_{chunk_index}",
            "text": chunk
            }
        )
        chunk_index += 1
    print(chunked_records)
    #time.sleep(3)

df_chunks = pd.DataFrame(chunked_records)
output_path = Path("rag_chunks_token_based_v3.csv")
df_chunks.to_csv(output_path,index=False)
