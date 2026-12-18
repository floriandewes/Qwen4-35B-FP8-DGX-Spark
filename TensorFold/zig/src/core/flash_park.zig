//! Single-process park hook. Flashnext binds the Cuda at open; the HTTP routes call it.
//! One shared engine_api module, so the server and the family see the same record.

pub const Ops = struct {
    ctx: *anyopaque,
    resident: *const fn (*anyopaque) bool,
    shed: *const fn (*anyopaque) anyerror!void,
    restore: *const fn (*anyopaque) anyerror!void,
};

var ops: ?Ops = null;

pub fn bind(o: Ops) void {
    ops = o;
}

pub fn current() ?Ops {
    return ops;
}
