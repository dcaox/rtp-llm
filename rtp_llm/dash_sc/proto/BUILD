# BUILD for dash_sc inference proto (predict_v2, DashSc trimmed subset).
# predict_v2.proto is self-contained (model_config.proto was removed); the
# Python pb pipeline mirrors rtp_llm/cpp/model_rpc/proto (py_binary + genrule
# + py_library).
load("//bazel:tf_proto.bzl", "cc_proto_library")

# ---------- C++ proto ----------
cc_proto_library(
    name = "predict_v2_cc",
    srcs = ["predict_v2.proto"],
    use_grpc_plugin = True,
    include = ".",
    default_header = True,
    cc_libs = ["@com_google_protobuf//:protobuf"],
    visibility = ["//visibility:public"],
)

# ---------- Python protos (like model_rpc) ----------
py_binary(
    name = "create_grpc_proto",
    srcs = ["create_grpc_proto.py"],
    data = ["predict_v2.proto"],
    deps = ["//rtp_llm:grpcio-tools", "//rtp_llm:setuptools"],
    visibility = ["//visibility:public"],
)

genrule(
    name = "predict_v2_py",
    srcs = [],
    outs = [
        "predict_v2_pb2.py",
        "predict_v2_pb2_grpc.py",
        "__init__.py",
    ],
    cmd = "$(location :create_grpc_proto) $(@D)",
    tools = [":create_grpc_proto"],
)

py_library(
    name = "predict_v2_py_proto",
    srcs = [":predict_v2_py"],
    visibility = ["//visibility:public"],
)
