import os
import openai
from dotenv import load_dotenv
import time

load_dotenv()
openai.api_key = os.getenv("OPEN_ROUTER_KEY")
openai.api_base = "https://openrouter.ai/api/v1"


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_TEXT_DIR = os.path.join(BASE_DIR, "data", "output_texts")
SUMMARY_OUTPUT_DIR = os.path.join(BASE_DIR, "data", "summaries")
os.makedirs(SUMMARY_OUTPUT_DIR, exist_ok=True)

# Model name
MODEL_NAME = "deepseek/deepseek-r1:free"

def summarize_report(text: str) -> str:
    prompt = f"""
You are a clinical expert specializing in diagnostic report analysis.

Carefully read the following raw medical report and provide a comprehensive, clear, and structured summary. Your summary should help a healthcare professional or patient understand the key aspects of the report. Follow this structure:

1. **Overview**:
   - Provide a brief summary of the report’s type (e.g., blood test, metabolic panel, etc.).
   - Mention if it contains any urgent or abnormal findings.

2. **Patient Information** (if available):
   - Gender, date, or patient ID (if mentioned in the report).

3. **Positive Attributes**:
   - Good values in report.
   - Try to list as much as possible.

4. **Key Findings**:
   - List all test names with values.
   - Clearly mention whether each value is **Normal**, **High**, or **Low**.
   - Include reference ranges if present.

5. **Abnormalities and Concerns**:
   - Highlight **any abnormal test values** and their potential clinical significance.
   - Suggest common causes or conditions linked to these abnormalities.

6. **Pattern Recognition**:
   - Identify if multiple results point to a related condition.
   - Mention whether results suggest inflammation, infection, anemia, or organ dysfunction.

7. **Recommendations**:
   - Suggest what a patient should do next (e.g., consult a physician, follow-up tests).
   - Clearly state if **immediate medical attention** is needed.

8. **Medical Follow-Up Advice**:
   - Suggest which specialist to consult (e.g., cardiologist, endocrinologist).
   - Mention further diagnostic tests, if any.

9. **Lifestyle Improvement and Home Remedies**:
   - Provide do's and dont's.
   - Recommend diet, exercise, or habits to improve conditions.
   - Suggest natural remedies, if appropriate.

10. **Disclaimer**:
   - *"This summary is AI-generated for informational purposes and is not a substitute for professional medical advice."*
   - If you do not have enough information mention it thereby.

Here is the medical report text:

{text}
"""

    try:
        response = openai.ChatCompletion.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            stream=True
        )

        print("\nGenerating Summary ...\n")
        full_output = []
        #print(response)
        #time.sleep(3)
        for chunk in response:
            #print("for loop")
            #print(f"chunk: {chunk}")
            delta = chunk["choices"][0]["delta"]
            #print (f"delta: {delta}")
            #time.sleep(3)
            content = delta.get("content", "")
            #print(f"content: {content}")
            #time.sleep(3)
            print(content, end="", flush=True) # active data initialization
            full_output.append(content)

        print("\nSummary generation complete.\n")
        return "".join(full_output)

    except Exception as e:
        print(f"API error: {e}")
        return ""

def main():
    for file in os.listdir(INPUT_TEXT_DIR):
        if not file.endswith(".txt"):
            continue

        input_path = os.path.join(INPUT_TEXT_DIR, file)
        file_wo_ext = os.path.splitext(file)[0]
        output_path = os.path.join(SUMMARY_OUTPUT_DIR, f"{file_wo_ext}_summary.txt")

        print(f"\nProcessing file: {file}\n")
        with open(input_path, "r", encoding="utf-8") as f:
            report_text = f.read()

        summary = summarize_report(report_text)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(summary)

        print(f"\nSummary saved at: {output_path}\n")

if __name__ == "__main__":
    main()


