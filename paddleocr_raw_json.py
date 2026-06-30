import json
import os
import requests
import sys
import time

JOB_URL = "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"
TOKEN = "77eacea6adfd037e6e9ac269253f219c62db41ab"
MODEL = "PaddleOCR-VL-1.6"

file_path = "光华-生化肝肾功能.jpg"

headers = {
    "Authorization": f"bearer {TOKEN}",
}

optional_payload = {
    "useDocOrientationClassify": False,
    "useDocUnwarping": False,
    "useChartRecognition": False,
}

print(f"Processing file: {file_path}")

if not os.path.exists(file_path):
    print(f"Error: File not found at {file_path}")
    sys.exit(1)

data = {
    "model": MODEL,
    "optionalPayload": json.dumps(optional_payload)
}

with open(file_path, "rb") as f:
    files = {"file": f}
    job_response = requests.post(JOB_URL, headers=headers, data=data, files=files)

print(f"Response status: {job_response.status_code}")
if job_response.status_code != 200:
    print(f"Response content: {job_response.text}")

assert job_response.status_code == 200
jobId = job_response.json()["data"]["jobId"]
print(f"Job submitted successfully. job id: {jobId}")
print("Start polling for results")

jsonl_url = ""
while True:
    job_result_response = requests.get(f"{JOB_URL}/{jobId}", headers=headers)
    assert job_result_response.status_code == 200
    state = job_result_response.json()["data"]["state"]
    if state == 'pending':
        print("The current status of the job is pending")
    elif state == 'running':
        try:
            total_pages = job_result_response.json()['data']['extractProgress']['totalPages']
            extracted_pages = job_result_response.json()['data']['extractProgress']['extractedPages']
            print(f"The current status of the job is running, total pages: {total_pages}, extracted pages: {extracted_pages}")
        except KeyError:
             print("The current status of the job is running...")
    elif state == 'done':
        extracted_pages = job_result_response.json()['data']['extractProgress']['extractedPages']
        start_time = job_result_response.json()['data']['extractProgress']['startTime']
        end_time = job_result_response.json()['data']['extractProgress']['endTime']
        print(f"Job completed, successfully extracted pages: {extracted_pages}, start time: {start_time}, end time: {end_time}")
        jsonl_url = job_result_response.json()['data']['resultUrl']['jsonUrl']
        break
    elif state == "failed":
        error_msg = job_result_response.json()['data']['errorMsg']
        print(f"Job failed, failure reason：{error_msg}")
        sys.exit()

    time.sleep(5)

if jsonl_url:
    jsonl_response = requests.get(jsonl_url)
    jsonl_response.raise_for_status()
    
    raw_jsonl_path = "output/raw_result.jsonl"
    os.makedirs("output", exist_ok=True)
    with open(raw_jsonl_path, "w", encoding="utf-8") as f:
        f.write(jsonl_response.text)
    print(f"Raw JSONL saved to: {raw_jsonl_path}")
    
    lines = jsonl_response.text.strip().split('\n')
    for line_num, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        data = json.loads(line)
        result = data["result"]
        
        for i, res in enumerate(result["layoutParsingResults"]):
            print(f"\n=== layoutParsingResults[{i}] keys ===")
            print(list(res.keys()))
            
            if "prunedResult" in res:
                pruned_path = f"output/pruned_result_{i}.json"
                with open(pruned_path, "w", encoding="utf-8") as f:
                    json.dump(res["prunedResult"], f, ensure_ascii=False, indent=2)
                print(f"prunedResult saved to: {pruned_path}")
                print(f"prunedResult type: {type(res['prunedResult'])}")
                if isinstance(res["prunedResult"], list):
                    print(f"prunedResult length: {len(res['prunedResult'])}")
                    if len(res["prunedResult"]) > 0:
                        print(f"First item keys: {list(res['prunedResult'][0].keys()) if isinstance(res['prunedResult'][0], dict) else type(res['prunedResult'][0])}")
                elif isinstance(res["prunedResult"], dict):
                    print(f"prunedResult keys: {list(res['prunedResult'].keys())}")
            
            if "markdown" in res:
                print(f"markdown keys: {list(res['markdown'].keys())}")
                print(f"markdown.text length: {len(res['markdown']['text'])}")
