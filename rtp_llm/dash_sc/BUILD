# BUILD for rtp_llm/dash_sc: Python frontend gRPC (same pattern as model_rpc).
load("@arch_config//:arch_select.bzl", "requirement")

requirement(["grpcio"])

# Scripts and data to be packaged with the wheel (dash_sc gRPC client).
filegroup(
    name = "grpc_client_scripts",
    srcs = [
        "grpc_client_run.sh",
    ],
    visibility = ["//visibility:public"],
)

py_library(
    name = "dash_sc_grpc_server",
    srcs = [
        "__init__.py",
        "access_log.py",
        "access_record.py",
        "access_redaction.py",
        "app.py",
        "client.py",
        "codec.py",
        "grpc_metrics.py",
        "inference/__init__.py",
        "inference/__main__.py",
        "inference/response_emitter.py",
        "inference/servicer.py",
        "proxy/__init__.py",
        "proxy/__main__.py",
        "proxy/service_route.py",
        "proxy/service_route_config.py",
        "proxy/servicer.py",
        "repetition_monitor.py",
        "server.py",
        "status.py",
        "structural_tag.py",
        "think.py",
    ],
    data = [
        ":grpc_client_scripts",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/server:server",
        ":grpcio",
        "//rtp_llm/access_logger:access_logger",
        "//rtp_llm/dash_sc/proto:predict_v2_py_proto",
        "//rtp_llm/metrics:metrics",
        "//rtp_llm:utils",
    ],
)

py_library(
    name = "dash_sc_test_support",
    testonly = True,
    srcs = [
        "test/support/__init__.py",
        "test/support/asserts.py",
        "test/support/dsv4.py",
        "test/support/fakes.py",
        "test/support/proto.py",
    ],
    visibility = ["//visibility:public"],
    deps = [
        "//rtp_llm/dash_sc/proto:predict_v2_py_proto",
    ],
)

py_test(
    name = "codec_test",
    srcs = ["test/codec_test.py"],
    deps = [
        "//rtp_llm:testlib",
        ":dash_sc_test_support",
    ],
    imports = [],
    exec_properties = {"gpu": "A10"},
)

py_test(
    name = "think_test",
    srcs = ["test/think_test.py"],
    main = "test/think_test.py",
    deps = ["//rtp_llm:testlib"],
    imports = [],
    exec_properties = {"gpu": "A10"},
)

py_test(
    name = "inference_servicer_test",
    srcs = ["test/inference/servicer_test.py"],
    main = "test/inference/servicer_test.py",
    deps = [
        "//rtp_llm:testlib",
        ":dash_sc_test_support",
    ],
    imports = [],
    exec_properties = {"gpu": "A10"},
)

py_test(
    name = "inference_health_test",
    srcs = ["test/inference/health_test.py"],
    main = "test/inference/health_test.py",
    deps = [
        "//rtp_llm:testlib",
        ":dash_sc_grpc_server",
        "//rtp_llm/dash_sc/proto:predict_v2_py_proto",
    ],
    imports = [],
    exec_properties = {"gpu": "A10"},
)

py_test(
    name = "proxy_servicer_test",
    srcs = ["test/proxy/servicer_test.py"],
    main = "test/proxy/servicer_test.py",
    deps = [
        "//rtp_llm:testlib",
        ":dash_sc_test_support",
    ],
    imports = [],
    exec_properties = {"gpu": "A10"},
)

py_test(
    name = "access_log_test",
    srcs = ["test/access_log_test.py"],
    deps = ["//rtp_llm:testlib"],
    imports = [],
    exec_properties = {"gpu": "A10"},
)

py_test(
    name = "repetition_monitor_test",
    srcs = ["test/repetition_monitor_test.py"],
    deps = ["//rtp_llm:testlib"],
    imports = [],
    exec_properties = {"gpu": "A10"},
)

py_test(
    name = "app_test",
    srcs = ["test/app_test.py"],
    deps = ["//rtp_llm:testlib"],
    imports = [],
    exec_properties = {"gpu": "A10"},
)
