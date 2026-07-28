#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dify 智能体并发负载测试脚本
用于测试 Dify 应用（Chatbot / Agent / Workflow）在不同并发下的延迟表现，
为硬件资源测算提供数据支撑。

用法示例:
    python dify_load_test.py \
        --api-key YOUR_API_KEY \
        --base-url http://localhost/v1 \
        --app-type chatbot \
        --query "请给出一份健康饮食建议" \
        --concurrency 1 5 10 20 \
        --requests-per-level 50 \
        --output report.csv
"""

import argparse
import csv
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import List, Optional

import requests


@dataclass
class RequestResult:
    """单次请求结果"""
    concurrency_level: int           # 当前并发级别
    request_index: int               # 请求序号
    start_time: float                # 请求开始时间戳
    first_byte_latency_ms: float = 0.0   # 首字节/首Token延迟 (ms)
    total_latency_ms: float = 0.0        # 总延迟 (ms)
    success: bool = False            # 是否成功
    http_status: int = 0             # HTTP 状态码
    error_message: str = ""          # 错误信息
    tokens_generated: int = 0        # 生成token数（如可获取）
    response_text: str = ""          # 响应内容摘要


@dataclass
class LevelSummary:
    """单个并发级别的汇总统计"""
    concurrency: int
    total_requests: int
    success_count: int
    fail_count: int
    rps: float                       # 每秒请求数
    avg_total_ms: float
    p50_total_ms: float
    p95_total_ms: float
    p99_total_ms: float
    avg_first_byte_ms: float
    p95_first_byte_ms: float
    min_total_ms: float
    max_total_ms: float
    timestamp: str


class DifyLoadTester:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        app_type: str,          # chatbot | agent | workflow
        query: str,
        user_id: str = "load_tester",
        timeout: int = 120,
        stream: bool = True,
        workflow_inputs: Optional[dict] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.app_type = app_type.lower()
        self.query = query
        self.user_id = user_id
        self.timeout = timeout
        self.stream = stream
        self.workflow_inputs = workflow_inputs or {}

        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        # 根据应用类型确定端点
        if self.app_type in ("chatbot", "agent", "chat"):
            self.endpoint = f"{self.base_url}/chat-messages"
            self.is_chat = True
        elif self.app_type in ("workflow", "flow"):
            self.endpoint = f"{self.base_url}/workflows/run"
            self.is_chat = False
        else:
            raise ValueError(f"不支持的 app_type: {app_type}，请使用 chatbot/agent/workflow")

    def _make_payload(self) -> dict:
        if self.is_chat:
            return {
                "inputs": {},
                "query": self.query,
                "response_mode": "streaming" if self.stream else "blocking",
                "conversation_id": "",   # 空字符串表示新会话
                "user": self.user_id,
            }
        else:
            return {
                "inputs": self.workflow_inputs,
                "response_mode": "streaming" if self.stream else "blocking",
                "user": self.user_id,
            }

    def send_request(self, concurrency_level: int, request_index: int) -> RequestResult:
        """发送单个请求并记录延迟"""
        result = RequestResult(
            concurrency_level=concurrency_level,
            request_index=request_index,
            start_time=time.time(),
        )

        payload = self._make_payload()
        first_byte_time: Optional[float] = None
        total_text = []

        try:
            if self.stream:
                # 流式请求：逐行读取，计算首字节和总时间
                with requests.post(
                    self.endpoint,
                    headers=self.headers,
                    json=payload,
                    timeout=self.timeout,
                    stream=True,
                ) as resp:
                    result.http_status = resp.status_code

                    if resp.status_code != 200:
                        result.error_message = f"HTTP {resp.status_code}: {resp.text[:500]}"
                        result.success = False
                        result.total_latency_ms = (time.time() - result.start_time) * 1000
                        return result

                    # 逐行读取 SSE 流
                    for line in resp.iter_lines():
                        if line:
                            if first_byte_time is None:
                                first_byte_time = time.time()

                            decoded = line.decode("utf-8", errors="ignore")
                            if decoded.startswith("data:"):
                                data_str = decoded[5:].strip()
                                if data_str == "[DONE]":
                                    break
                                try:
                                    event = json.loads(data_str)
                                    # 提取文本（不同事件类型）
                                    if event.get("event") in ("agent_message", "message", "workflow_node_finished"):
                                        answer = event.get("answer", "")
                                        if answer:
                                            total_text.append(answer)
                                    # 尝试获取token使用量
                                    if event.get("event") == "message_end":
                                        usage = event.get("metadata", {}).get("usage", {})
                                        result.tokens_generated = usage.get("total_tokens", 0)
                                except json.JSONDecodeError:
                                    pass

                    end_time = time.time()
                    result.first_byte_latency_ms = (
                        (first_byte_time - result.start_time) * 1000
                        if first_byte_time else 0
                    )
                    result.total_latency_ms = (end_time - result.start_time) * 1000
                    result.success = True
                    result.response_text = "".join(total_text)[:200]
            else:
                # 阻塞式请求
                resp = requests.post(
                    self.endpoint,
                    headers=self.headers,
                    json=payload,
                    timeout=self.timeout,
                )
                result.http_status = resp.status_code
                end_time = time.time()

                if resp.status_code == 200:
                    result.success = True
                    body = resp.json()
                    if isinstance(body, dict):
                        result.response_text = str(body.get("answer", body))[:200]
                        # 尝试获取token数
                        usage = body.get("metadata", {}).get("usage", {})
                        result.tokens_generated = usage.get("total_tokens", 0)
                else:
                    result.error_message = f"HTTP {resp.status_code}: {resp.text[:500]}"

                result.first_byte_latency_ms = (end_time - result.start_time) * 1000
                result.total_latency_ms = (end_time - result.start_time) * 1000

        except requests.exceptions.Timeout:
            result.error_message = "请求超时"
            result.total_latency_ms = (time.time() - result.start_time) * 1000
        except requests.exceptions.ConnectionError as e:
            result.error_message = f"连接错误: {str(e)[:200]}"
            result.total_latency_ms = (time.time() - result.start_time) * 1000
        except Exception as e:
            result.error_message = f"异常: {str(e)[:200]}"
            result.total_latency_ms = (time.time() - result.start_time) * 1000

        return result

    def run_level(self, concurrency: int, num_requests: int) -> List[RequestResult]:
        """运行单个并发级别的测试"""
        results: List[RequestResult] = []
        completed = 0
        lock = threading.Lock()

        print(f"\n[并发级别: {concurrency}] 启动 {num_requests} 个请求...")
        level_start = time.time()

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(self.send_request, concurrency, i): i
                for i in range(num_requests)
            }

            for future in as_completed(futures):
                try:
                    res = future.result()
                except Exception as e:
                    res = RequestResult(
                        concurrency_level=concurrency,
                        request_index=futures[future],
                        start_time=time.time(),
                        success=False,
                        error_message=f"Future异常: {e}",
                    )

                with lock:
                    results.append(res)
                    completed += 1
                    if completed % 10 == 0 or completed == num_requests:
                        print(f"  ...已完成 {completed}/{num_requests}")

        level_duration = time.time() - level_start
        success_count = sum(1 for r in results if r.success)
        print(f"[并发级别: {concurrency}] 完成，成功率: {success_count}/{num_requests}, "
              f"耗时: {level_duration:.2f}s, RPS: {num_requests/level_duration:.2f}")
        return results

    @staticmethod
    def summarize(results: List[RequestResult], concurrency: int) -> LevelSummary:
        """对结果进行统计汇总"""
        total = len(results)
        successes = [r for r in results if r.success]
        success_count = len(successes)
        fail_count = total - success_count

        if not successes:
            return LevelSummary(
                concurrency=concurrency,
                total_requests=total,
                success_count=success_count,
                fail_count=fail_count,
                rps=0.0,
                avg_total_ms=0.0,
                p50_total_ms=0.0,
                p95_total_ms=0.0,
                p99_total_ms=0.0,
                avg_first_byte_ms=0.0,
                p95_first_byte_ms=0.0,
                min_total_ms=0.0,
                max_total_ms=0.0,
                timestamp=datetime.now().isoformat(),
            )

        total_latencies = [r.total_latency_ms for r in successes]
        first_byte_latencies = [r.first_byte_latency_ms for r in successes if r.first_byte_latency_ms > 0]

        def percentile(data: List[float], p: float) -> float:
            sorted_data = sorted(data)
            k = (len(sorted_data) - 1) * p
            f = int(k)
            c = f + 1 if f + 1 < len(sorted_data) else f
            if f == c:
                return sorted_data[f]
            return sorted_data[f] * (c - k) + sorted_data[c] * (k - f)

        # 计算RPS：用最后一个请求完成时间减去第一个请求开始时间
        start_times = [r.start_time for r in successes]
        if len(start_times) > 1:
            duration = max(start_times) - min(start_times)
            rps = len(successes) / duration if duration > 0 else 0.0
        else:
            rps = 0.0

        return LevelSummary(
            concurrency=concurrency,
            total_requests=total,
            success_count=success_count,
            fail_count=fail_count,
            rps=rps,
            avg_total_ms=statistics.mean(total_latencies),
            p50_total_ms=percentile(total_latencies, 0.50),
            p95_total_ms=percentile(total_latencies, 0.95),
            p99_total_ms=percentile(total_latencies, 0.99),
            avg_first_byte_ms=statistics.mean(first_byte_latencies) if first_byte_latencies else 0.0,
            p95_first_byte_ms=percentile(first_byte_latencies, 0.95) if first_byte_latencies else 0.0,
            min_total_ms=min(total_latencies),
            max_total_ms=max(total_latencies),
            timestamp=datetime.now().isoformat(),
        )


def write_csv(results: List[RequestResult], filepath: str):
    """将原始结果写入 CSV"""
    if not results:
        return
    keys = list(asdict(results[0]).keys())
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))
    print(f"原始数据已保存: {filepath}")


def write_summary_csv(summaries: List[LevelSummary], filepath: str):
    """将汇总结果写入 CSV"""
    if not summaries:
        return
    keys = list(asdict(summaries[0]).keys())
    with open(filepath, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for s in summaries:
            writer.writerow(asdict(s))
    print(f"汇总数据已保存: {filepath}")


def print_summary_table(summaries: List[LevelSummary]):
    """打印汇总表格"""
    print("\n" + "=" * 120)
    print(f"{'并发':>6} | {'总请求':>6} | {'成功':>6} | {'失败':>6} | {'RPS':>8} | "
          f"{'平均总延迟':>10} | {'P50总延迟':>10} | {'P95总延迟':>10} | {'P99总延迟':>10} | "
          f"{'平均首字节':>10} | {'P95首字节':>10}")
    print("-" * 120)
    for s in summaries:
        print(
            f"{s.concurrency:>6} | {s.total_requests:>6} | {s.success_count:>6} | {s.fail_count:>6} | "
            f"{s.rps:>8.2f} | {s.avg_total_ms:>10.1f} | {s.p50_total_ms:>10.1f} | "
            f"{s.p95_total_ms:>10.1f} | {s.p99_total_ms:>10.1f} | {s.avg_first_byte_ms:>10.1f} | "
            f"{s.p95_first_byte_ms:>10.1f}"
        )
    print("=" * 120)


def main():
    parser = argparse.ArgumentParser(description="Dify 智能体并发负载测试")
    parser.add_argument("--base-url", required=True, help="Dify API 基础地址，如 http://localhost/v1")
    parser.add_argument("--api-key", required=True, help="Dify API Key")
    parser.add_argument(
        "--app-type",
        required=True,
        choices=["chatbot", "agent", "workflow"],
        help="应用类型",
    )
    parser.add_argument("--query", default="请给出一份健康饮食建议", help="测试query（chatbot/agent时使用）")
    parser.add_argument(
        "--concurrency",
        nargs="+",
        type=int,
        default=[1, 5, 10],
        help="并发级别列表，如: 1 5 10 20",
    )
    parser.add_argument("--requests-per-level", type=int, default=50, help="每个并发级别发送的请求数")
    parser.add_argument("--timeout", type=int, default=120, help="单个请求超时时间(秒)")
    parser.add_argument("--stream", action="store_true", default=True, help="使用流式模式(默认True)")
    parser.add_argument("--no-stream", action="store_false", dest="stream", help="使用阻塞模式")
    parser.add_argument("--user-id", default="load_tester", help="Dify user标识")
    parser.add_argument("--output-prefix", default="dify_load_test", help="输出文件前缀")
    parser.add_argument(
        "--workflow-inputs",
        type=str,
        default="{}",
        help='workflow类型时的输入参数JSON字符串，如:\'{"name":"张三"}\'',
    )

    args = parser.parse_args()

    # 解析 workflow inputs
    wf_inputs = {}
    if args.workflow_inputs:
        try:
            wf_inputs = json.loads(args.workflow_inputs)
        except json.JSONDecodeError:
            print("警告: --workflow-inputs 不是合法JSON，将使用空对象")

    tester = DifyLoadTester(
        base_url=args.base_url,
        api_key=args.api_key,
        app_type=args.app_type,
        query=args.query,
        user_id=args.user_id,
        timeout=args.timeout,
        stream=args.stream,
        workflow_inputs=wf_inputs,
    )

    all_results: List[RequestResult] = []
    all_summaries: List[LevelSummary] = []

    print("=" * 60)
    print("Dify 智能体并发负载测试启动")
    print(f"目标地址: {args.base_url}")
    print(f"应用类型: {args.app_type}")
    print(f"流式模式: {args.stream}")
    print(f"并发阶梯: {args.concurrency}")
    print(f"每级请求: {args.requests_per_level}")
    print("=" * 60)

    for conc in args.concurrency:
        level_results = tester.run_level(conc, args.requests_per_level)
        all_results.extend(level_results)
        summary = DifyLoadTester.summarize(level_results, conc)
        all_summaries.append(summary)

    # 输出汇总
    print_summary_table(all_summaries)

    # 保存文件
    raw_csv = f"{args.output_prefix}_raw.csv"
    summary_csv = f"{args.output_prefix}_summary.csv"
    write_csv(all_results, raw_csv)
    write_summary_csv(all_summaries, summary_csv)

    # 保存 JSON 便于后续分析
    json_path = f"{args.output_prefix}_raw.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in all_results], f, ensure_ascii=False, indent=2)
    print(f"原始 JSON 已保存: {json_path}")

    print("\n测试完成！可将 summary CSV 提供给硬件团队进行资源测算。")


if __name__ == "__main__":
    main()
