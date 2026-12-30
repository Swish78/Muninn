use std::process::Command;

fn huginn() -> Command {
    Command::new(env!("CARGO_BIN_EXE_huginn"))
}

#[test]
fn gen_then_run_compares_all_three_policies() {
    let trace_path =
        std::env::temp_dir().join(format!("huginn_cli_test_{}.jsonl", std::process::id()));

    let gen_out = huginn()
        .args([
            "gen",
            "--kind",
            "shared-system",
            "--requests",
            "24",
            "--rate",
            "10",
            "--seed",
            "42",
            "--out",
            trace_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        gen_out.status.success(),
        "gen failed: {}",
        String::from_utf8_lossy(&gen_out.stderr)
    );

    let run_out = huginn()
        .args([
            "run",
            "--trace",
            trace_path.to_str().unwrap(),
            "--workers",
            "3",
        ])
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&trace_path);

    assert!(
        run_out.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&run_out.stdout);
    assert!(stdout.contains("prefix-aware"), "stdout: {stdout}");
    assert!(stdout.contains("least-loaded"), "stdout: {stdout}");
    assert!(stdout.contains("round-robin"), "stdout: {stdout}");
}

#[test]
fn missing_trace_file_exits_nonzero_with_readable_error() {
    let out = huginn()
        .args(["run", "--trace", "does_not_exist_12345.jsonl"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("does_not_exist_12345.jsonl"),
        "stderr: {stderr}"
    );
}

#[test]
fn bad_policy_is_rejected() {
    let out = huginn()
        .args(["run", "--trace", "x.jsonl", "--policy", "not-a-policy"])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("not-a-policy"), "stderr: {stderr}");
}
