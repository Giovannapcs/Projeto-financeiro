import pandas as pd
import re
from docling.document_converter import DocumentConverter

# 1. Carregar e Converter o documento original
source = r"C:\Users\suporte_ios\Codigos\Projeto financeiro\Financeiro Anual BD Laurytha.xlsx"
converter = DocumentConverter()
result = converter.convert(source)

# Salvar o documento original em Markdown 
with open("pdf_original.md", "w", encoding='utf-8') as f:
    f.write(result.document.export_to_markdown())

print("Documento original salvo em pdf_original.md")

# 2. Pré-processar o conteúdo Markdown
markdown_content = result.document.export_to_markdown()


def safe_eval(expression):
    
    expression_str = str(expression).strip().replace(' ', '')
    
    
    expression_str = expression_str.replace('None', '0')
    
 
    if expression_str.lower() in ['bia', 'jardim']:
        return 0 
    
    
    if not re.match(r"^[0-9.+\-*/()]*$", expression_str):
        return expression 
    
    try:
        return eval(expression_str)
    except (NameError, SyntaxError):
        return expression 


processed_tables = []
tables = markdown_content.split('\n\n')

for table_text in tables:
    if not table_text.strip():
        continue
    
 
   
    lines = [line.strip().strip('|').split('|') for line in table_text.strip().split('\n') if line.strip() and not line.startswith('---')]
    
    
    if len(lines) < 2:
        processed_tables.append(table_text)
        continue

    columns = [c.strip() for c in lines[0]]
    df = pd.DataFrame(lines[1:], columns=columns)

    
    for col in columns:
        if any(c in str(df[col].iloc[0]) for c in ['=', '+', '-', '*', '/']):
            df[col] = df[col].apply(safe_eval)
    
    
    processed_tables.append(df.to_markdown(index=False))

# 3. Salvar o documento Markdown pré-processado
with open("pdf.md", "w", encoding='utf-8') as f:
    f.write('\n\n'.join(processed_tables))

print("Documento pré-processado salvo em pdf.md")
print(result.document.export_to_text())
print(result.document.export_to_markdown())