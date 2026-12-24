use macros::native;
use shared::Ty;
use vm::{Ctx, api::Api};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    api.add_assoc(Ty::Bool, random);
}

/// Returns `true` or `false`, each with equal chance.
///
/// ```lina
/// let side = if bool::random() "heads" else "tails";
/// ```
#[native]
#[effects(rng)]
fn random<'gc>(ctx: Ctx<'gc>) -> Result<bool, vm::RtErr> {
    Ok(super::rng::unit(ctx, "bool::random")? < 0.5)
}
