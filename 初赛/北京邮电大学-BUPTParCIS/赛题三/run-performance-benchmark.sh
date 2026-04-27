#!/bin/bash
set -e

check_npus() {
  # shellcheck disable=SC2155
  declare -g npu_count=$(npu-smi info -l | grep "Total Count" | awk -F ':' '{print $2}' | tr -d ' ')
  
  if [[ -z "$npu_count" || "$npu_count" -eq 0 ]]; then
    echo "Need at least 1 NPU to run benchmarking."
    exit 1
  else
    echo "found NPU conut: $npu_count"
  fi

  npu_type=$(npu-smi info | grep -E "^\| [0-9]+" | awk -F '|' '{print $2}' | awk '{$1=$1;print}' | awk '{print $2}')

  echo "NPU type is: $npu_type"
}

ensure_sharegpt_downloaded() {
  local FILE="/home/chenjunjie/inference-speedup/data/ShareGPT_V3_unfiltered_cleaned_split.json"
  local DIR
  DIR=$(dirname "$FILE")

  if [ ! -f "$FILE" ]; then
    echo "$FILE not found, downloading from hf-mirror ..."
    mkdir -p "$DIR"
    wget -O "$FILE" https://hf-mirror.com/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
    if [ $? -ne 0 ]; then
      echo "Download failed!" >&2
      return 1
    fi
    echo "Download completed and saved to $FILE"
  else
    echo "$FILE already exists."
  fi
}

json2args() {
  # transforms the JSON string to command line args, and '_' is replaced to '-'
  local json_string=$1
  local args
  args=$(
    echo "$json_string" | jq -r '
      to_entries |
      map("--" + (.key | gsub("_"; "-")) + " " + (.value | tostring)) |
      join(" ")
    '
  )
  echo "$args"
}

wait_for_server() {
  local waited=0
  local timeout_sec=1200

  while (( waited < timeout_sec )); do
    if curl -s -X GET localhost:8000/health > /dev/null; then
      return 0
    fi
    echo "Waiting for vllm server to start..."
    sleep 1
    ((waited++))
  done

  echo "Timeout waiting for server"
  return 1
}

get_cur_npu_id() {
    npu-smi info -l | awk -F ':' '/NPU ID/ {print $2+0; exit}'
}

kill_npu_processes() {
  ps -aux
  lsof -t -i:8000 | xargs -r kill -9
  pgrep python3 | xargs -r kill -9
  # vLLM now names the process with VLLM prefix
  pgrep VLLM | xargs -r kill -9

  sleep 4
  rm -rf ~/.config/vllm
}

update_json_field() {
  local json_file="$1"
  local field_name="$2"
  local field_value="$3"

  jq --arg value "$field_value" \
     --arg key "$field_name" \
     '.[$key] = $value' "$json_file" > "${json_file}.tmp" && \
     mv "${json_file}.tmp" "$json_file"
}

run_latency_tests() {
  local latency_test_file=$1

  jq -c '.[]' "$latency_test_file" | while read -r params; do
    test_name=$(echo "$params" | jq -r '.test_name')
    if [[ ! "$test_name" =~ ^latency_ ]]; then
      echo "In latency-test.json, test_name must start with \"latency_\"."
      exit 1
    fi

    if [[ -n "$TEST_SELECTOR" ]] && [[ ! "$test_name" =~ $TEST_SELECTOR ]]; then
      echo "Skip test case $test_name."
      continue
    fi

    latency_params=$(echo "$params" | jq -r '.parameters')
    latency_args=$(json2args "$latency_params")
    for arg in $latency_args; do
      echo "$arg"
    done

    latency_command="vllm bench latency \
      --output-json $RESULTS_FOLDER/${test_name}.json \
      $latency_args"

    echo "Running test case $test_name"
    eval "$latency_command"
    
    model_name=$(echo "$latency_params" | jq -r '.model')
    update_json_field "$RESULTS_FOLDER/${test_name}.json" "model_name" "$model_name"
    kill_npu_processes
  done
}

run_throughput_tests() {
  local throughput_test_file=$1

  jq -c '.[]' "$throughput_test_file" | while read -r params; do
    test_name=$(echo "$params" | jq -r '.test_name')
    if [[ ! "$test_name" =~ ^throughput_ ]]; then
      echo "In throughput-test.json, test_name must start with \"throughput_\"."
      exit 1
    fi

    if [[ -n "$TEST_SELECTOR" ]] && [[ ! "$test_name" =~ $TEST_SELECTOR ]]; then
      echo "Skip test case $test_name."
      continue
    fi

    throughput_params=$(echo "$params" | jq -r '.parameters')
    throughput_args=$(json2args "$throughput_params")

    throughput_command="vllm bench throughput \
      --output-json $RESULTS_FOLDER/${test_name}.json \
      $throughput_args"

    echo "Running test case $test_name"
    eval "$throughput_command"

    model_name=$(echo "$throughput_params" | jq -r '.model')
    update_json_field "$RESULTS_FOLDER/${test_name}.json" "model_name" "$model_name"
    kill_npu_processes
  done
}

run_serving_tests() {
  local serving_test_file=$1

  jq -c '.[]' "$serving_test_file" | while read -r params; do
    test_name=$(echo "$params" | jq -r '.test_name')
    if [[ ! "$test_name" =~ ^serving_ ]]; then
      echo "In serving-test.json, test_name must start with \"serving_\"."
      exit 1
    fi

    if [[ -n "$TEST_SELECTOR" ]] && [[ ! "$test_name" =~ $TEST_SELECTOR ]]; then
      echo "Skip test case $test_name."
      continue
    fi

    server_params=$(echo "$params" | jq -r '.server_parameters')
    client_params=$(echo "$params" | jq -r '.client_parameters')
    server_args=$(json2args "$server_params")
    client_args=$(json2args "$client_params")
    qps_list=$(echo "$params" | jq -r '.qps_list')
    qps_list=$(echo "$qps_list" | jq -r '.[] | @sh')
    
    server_model=$(echo "$server_params" | jq -r '.model')
    client_model=$(echo "$client_params" | jq -r '.model')
    if [[ $server_model != "$client_model" ]]; then
      echo "Server model and client model must be the same. Skip testcase $test_name."
      continue
    fi

    server_command="python3 \
      -m vllm.entrypoints.openai.api_server \
      $server_args"

    echo "Running test case $test_name"
    echo "Server command: $server_command"
    bash -c "$server_command" &
    server_pid=$!

    if wait_for_server; then
      echo "vllm server is up and running."
    else
      echo "vllm failed to start within the timeout period."
      kill -9 $server_pid
      kill_npu_processes
      return 1
    fi

    for qps in $qps_list; do
      if [[ "$qps" == *"inf"* ]]; then
        qps="inf"
      fi

      new_test_name=$test_name"_qps_"$qps

      client_command="vllm bench serve \
        --save-result \
        --result-dir $RESULTS_FOLDER \
        --result-filename ${new_test_name}.json \
        --request-rate $qps \
        $client_args"

      echo "Running test case $test_name with qps $qps"
      bash -c "$client_command"
      
      # Ensure model name is added to the serving result as well
      update_json_field "$RESULTS_FOLDER/${new_test_name}.json" "model_name" "$server_model"
    done

    kill -9 $server_pid
    kill_npu_processes
  done
}

# --- 新增功能：生成汇总报告 ---
generate_summary_csv() {
  local summary_file="$RESULTS_FOLDER/summary_report.csv"
  echo "=================================================="
  echo "Generating summary report: $summary_file"
  echo "=================================================="

  # 写入 CSV 表头
  echo "Test_Name,Model,Metric_Type,QPS(req/s),Throughput(tokens/s),Avg_Latency(ms),P99_Latency(ms),TTFT(ms),TPOT(ms)" > "$summary_file"

  # 遍历所有 JSON 结果文件
  for f in "$RESULTS_FOLDER"/*.json; do
    [ -f "$f" ] || continue
    
    # 初始化变量 (默认为 "-")
    local name model type qps="-" tps="-" lat="-" p99="-" ttft="-" tpot="-"
    
    name=$(basename "$f" .json)
    # 提取模型名称
    model=$(jq -r '.model_name // "-"' "$f")
    
    # 根据文件名前缀判断测试类型，并提取对应字段
    if [[ $name == latency_* ]]; then
      type="Latency"
      lat=$(jq -r '.avg_latency // "-"' "$f")
      p99=$(jq -r '.p99_latency // "-"' "$f")
    elif [[ $name == throughput_* ]]; then
      type="Throughput"
      qps=$(jq -r '.requests_per_second // "-"' "$f")
      tps=$(jq -r '.tokens_per_second // "-"' "$f")
    elif [[ $name == serving_* ]]; then
      type="Serving"
      qps=$(jq -r '.request_throughput // "-"' "$f")
      tps=$(jq -r '.output_throughput // "-"' "$f") # vllm bench serve 的 token 吞吐量字段
      ttft=$(jq -r '.mean_ttft_ms // "-"' "$f")
      tpot=$(jq -r '.mean_tpot_ms // "-"' "$f")
      lat=$(jq -r '.mean_e2e_latency_ms // "-"' "$f")
      p99=$(jq -r '.p99_e2e_latency_ms // "-"' "$f")
    else
      type="Other"
    fi
    
    # 将提取的数据追加到 CSV 文件
    echo "$name,$model,$type,$qps,$tps,$lat,$p99,$ttft,$tpot" >> "$summary_file"
  done
  
  # 在控制台打印预览
  if command -v column >/dev/null 2>&1; then
    column -s, -t < "$summary_file"
  else
    cat "$summary_file"
  fi
  echo "Summary report generated successfully."
}

cleanup() {
  rm -rf ./vllm_benchmarks
}

cleanup_on_error() {
  echo "An error occurred. Cleaning up results folder..."
}

main() {
  START_TIME=$(date +%s)
  check_npus
  
  (which wget && which curl) || (apt-get update && apt-get install -y wget curl)
  (which jq) || (apt-get update && apt-get -y install jq)
  (which lsof) || (apt-get update && apt-get install -y lsof)

  # shellcheck disable=SC2155
  export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')
  export VLLM_LOG_LEVEL="WARNING"
  export VLLM_USE_MODELSCOPE=True

  cd benchmarks || exit 1
  trap cleanup EXIT

  QUICK_BENCHMARK_ROOT=./

  declare -g RESULTS_FOLDER=results
  mkdir -p $RESULTS_FOLDER

  trap cleanup_on_error ERR
  ensure_sharegpt_downloaded
  
  run_latency_tests $QUICK_BENCHMARK_ROOT/tests/latency-tests.json
  run_serving_tests $QUICK_BENCHMARK_ROOT/tests/serving-tests.json
  run_throughput_tests $QUICK_BENCHMARK_ROOT/tests/throughput-tests.json

  # --- 在测试全部结束后调用生成报告函数 ---
  generate_summary_csv

  END_TIME=$(date +%s)
  ELAPSED_TIME=$((END_TIME - START_TIME))
  echo "Total execution time: $ELAPSED_TIME seconds"
}

main "$@"