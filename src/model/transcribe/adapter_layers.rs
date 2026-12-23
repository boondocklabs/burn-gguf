use super::super::online::Rank;
use super::*;
impl Linear {
    pub(in crate::model::transcribe) fn track(&mut self) {
        let w = match &self.weight {
            Matrix::Words(w) => w.unpack(),
            Matrix::Dense(w) => w.clone(),
        };
        self.weight = Matrix::Dense(w.autodiff());
        self.bias = self.bias.take().map(|v| v.autodiff());
        self.adapter = self.adapter.as_ref().map(Rank::tracked);
    }
    pub(in crate::model::transcribe) fn rank(&mut self) -> &mut Option<Rank> {
        &mut self.adapter
    }
}
impl Norm {
    pub(in crate::model::transcribe) fn track(&mut self) {
        self.weight = self.weight.clone().autodiff()
    }
}
impl Ffn {
    pub(in crate::model::transcribe) fn track(&mut self) {
        self.up.track();
        self.down.track();
        self.gate.track()
    }
    pub(in crate::model::transcribe) fn down_mut(&mut self) -> &mut Linear {
        &mut self.down
    }
}
impl Attention {
    pub(in crate::model::transcribe) fn projections(&mut self) -> [&mut Linear; 4] {
        [&mut self.q, &mut self.k, &mut self.v, &mut self.o]
    }
    pub(in crate::model::transcribe) fn track(&mut self) {
        for p in self.projections() {
            p.track()
        }
        self.q_norm.track();
        self.k_norm.track();
    }
}
