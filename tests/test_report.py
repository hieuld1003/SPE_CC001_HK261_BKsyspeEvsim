def report_case(test_name, inputs, expected, output):
    matches = output == expected
    status = "PASS" if matches else "FAIL"
    comparison = "match" if matches else "mismatch"
    print(
        f"[{status}] {test_name}\n"
        f"  input={inputs}\n"
        f"  expected={expected}\n"
        f"  output={output}\n"
        f"  compare={comparison}",
        flush=True,
    )
    return matches
