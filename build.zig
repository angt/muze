const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.option(std.builtin.Optimize, "optimize", "Optimization mode") orelse .fast;
    const force = b.option(bool, "retune", "Repeat the kernel benchmark") orelse false;
    const frozen = b.option(bool, "frozen", "Require and reuse this host's last plan without retuning") orelse false;
    const filter = b.option([]const u8, "filter", "Run tests matching this substring");
    const test_step = b.step("test", "Run model and kernel tests");

    if (frozen and (!target.query.isNative() or force)) {
        const fail = b.addFail("-Dfrozen requires a native build without -Dretune");
        b.getInstallStep().dependOn(&fail.step);
        test_step.dependOn(&fail.step);
        return;
    }
    if (target.result.ptrBitWidth() != 64) {
        const fail = b.addFail("muze requires a 64-bit target");
        b.getInstallStep().dependOn(&fail.step);
        test_step.dependOn(&fail.step);
        return;
    }
    const config = if (target.query.isNative()) blk: {
        const tune = b.addExecutable(.{
            .name = "muze-tune",
            .use_llvm = true,
            .root_module = b.createModule(.{
                .root_source_file = b.path(if (frozen) "src/frozen.zig" else "src/tune.zig"),
                .target = target,
                .optimize = if (frozen) .small else .fast,
            }),
        });
        const run = b.addRunArtifact(tune);
        run.has_side_effects = true;
        const output = run.addOutputFileArg2("tune_config.zig", .{});
        run.addDirectoryArg(.cache_root);
        run.addPassthruArgs();
        if (force) run.addArg("--retune");
        b.step("tune", "Probe and benchmark this host").dependOn(&run.step);
        break :blk output;
    } else b.path("src/cross.zig");
    // Compile the BF16 probe against the selected worker schedule.
    const draft_config = if (target.query.isNative()) blk: {
        const probe = b.addExecutable(.{
            .name = "muze-draft-probe",
            .use_llvm = true,
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/draft_probe.zig"),
                .target = target,
                .optimize = .fast,
                .strip = true,
            }),
        });
        probe.root_module.addImport("tune", b.createModule(.{ .root_source_file = config }));
        const run = b.addRunArtifact(probe);
        run.has_side_effects = true;
        const output = run.addOutputFileArg2("tune_config.zig", .{});
        run.addDirectoryArg(.cache_root);
        run.addFileArg(config);
        run.addArg(if (frozen) "frozen" else if (force) "retune" else "auto");
        if (b.top_level_steps.get("tune")) |step| step.step.dependOn(&run.step);
        break :blk output;
    } else config;
    b.getInstallStep().dependOn(&b.addInstallFile(draft_config, "tune_config.zig").step);

    const xet = b.dependency("xet", .{
        .target = target,
        .optimize = optimize,
    });
    const mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .strip = optimize == .fast or optimize == .small,
        .target = target,
        .optimize = optimize,
    });
    mod.addImport("xet", xet.module("xet"));
    mod.addImport("tune", b.createModule(.{
        .root_source_file = draft_config,
    }));
    const exe = b.addExecutable(.{
        .name = "muze",
        .root_module = mod,
        .use_llvm = true,
    });
    b.installArtifact(exe);
    const tests = b.addTest(.{
        .root_module = mod,
        .use_llvm = true,
        .filters = if (filter) |s| &.{s} else &.{},
    });
    test_step.dependOn(&b.addRunArtifact(tests).step);
}
