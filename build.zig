const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.graph.host;
    const optimize = b.option(std.builtin.Optimize, "optimize", "Optimization mode") orelse .fast;
    const force = b.option(bool, "retune", "Repeat the kernel benchmark") orelse false;
    const tune = b.addExecutable(.{ .name = "muze-tune", .use_llvm = true, .root_module = b.createModule(.{
        .root_source_file = b.path("src/tune.zig"),
        .target = target,
        .optimize = .fast,
    }) });
    const run = b.addRunArtifact(tune);
    run.has_side_effects = true;
    const config = run.addOutputFileArg2("tune_config.zig", .{});
    run.addDirectoryArg(.cache_root);
    const workload = b.option(enum { balanced, decode, draft, prefill }, "workload", "Tuning workload, default balanced") orelse .balanced;
    const verify = b.option(u8, "verify", "Verification width for the draft workload") orelse 4;
    run.addArg(@tagName(workload));
    run.addArg(b.fmt("{d}", .{verify}));
    run.addPassthruArgs();
    if (force) run.addArg("--retune");
    b.step("tune", "Probe and benchmark this host").dependOn(&run.step);
    b.getInstallStep().dependOn(&b.addInstallFile(config, "tune_config.zig").step);

    const xet = b.dependency("xet", .{ .target = target, .optimize = optimize });
    const mod = b.createModule(.{ .root_source_file = b.path("src/main.zig"), .strip = optimize == .fast or optimize == .small, .target = target, .optimize = optimize });
    mod.addImport("xet", xet.module("xet"));
    mod.addImport("tune", b.createModule(.{ .root_source_file = config }));
    const exe = b.addExecutable(.{ .name = "muze", .root_module = mod, .use_llvm = true });
    b.installArtifact(exe);
    const tests = b.addTest(.{ .root_module = mod, .use_llvm = true });
    b.step("test", "Run model and kernel tests").dependOn(&b.addRunArtifact(tests).step);
}
