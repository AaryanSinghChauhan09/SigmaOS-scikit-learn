#![forbid(unsafe_code)]
//! SigmaOS scikit-learn integration: ML pipeline and estimator management.
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SklearnError {
    #[error("pipeline not found: {0}")]
    PipelineNotFound(String),
    #[error("not fitted: {0}")]
    NotFitted(String),
    #[error("invalid cv_folds: {0}")]
    InvalidCvFolds(u32),
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum Estimator {
    LogisticRegression,
    RandomForest,
    SVM,
    GradientBoosting,
    KNeighbors,
    NaiveBayes,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum PipelineState {
    Unfitted,
    Fitted,
    Evaluated,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SklearnPipeline {
    pub name: String,
    pub estimator: Estimator,
    pub state: PipelineState,
    pub cv_folds: u32,
    pub metrics: Vec<(String, f64)>,
}
impl SklearnPipeline {
    pub fn new(name: &str, estimator: Estimator, cv_folds: u32) -> Result<Self, SklearnError> {
        if cv_folds < 2 {
            return Err(SklearnError::InvalidCvFolds(cv_folds));
        }
        Ok(Self {
            name: name.into(),
            estimator,
            state: PipelineState::Unfitted,
            cv_folds,
            metrics: vec![],
        })
    }
    pub fn fit(&mut self) {
        self.state = PipelineState::Fitted;
    }
    pub fn evaluate(&mut self, metric: &str, value: f64) -> Result<(), SklearnError> {
        if self.state == PipelineState::Unfitted {
            return Err(SklearnError::NotFitted(self.name.clone()));
        }
        self.metrics.push((metric.into(), value));
        self.state = PipelineState::Evaluated;
        Ok(())
    }
}

pub struct SklearnManager {
    pipelines: Vec<SklearnPipeline>,
}
impl SklearnManager {
    pub fn new() -> Self {
        Self { pipelines: vec![] }
    }
    pub fn add_pipeline(&mut self, p: SklearnPipeline) {
        self.pipelines.push(p);
    }
    pub fn get_pipeline(&self, name: &str) -> Result<&SklearnPipeline, SklearnError> {
        self.pipelines
            .iter()
            .find(|p| p.name == name)
            .ok_or_else(|| SklearnError::PipelineNotFound(name.into()))
    }
    pub fn fitted_pipelines(&self) -> Vec<&SklearnPipeline> {
        self.pipelines
            .iter()
            .filter(|p| p.state != PipelineState::Unfitted)
            .collect()
    }
}
impl Default for SklearnManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_fit_and_evaluate_aaa() {
        // Arrange
        let mut mgr = SklearnManager::new();
        let mut p = SklearnPipeline::new("clf", Estimator::RandomForest, 5).unwrap();
        // Act
        p.fit();
        p.evaluate("accuracy", 0.94).unwrap();
        mgr.add_pipeline(p);
        // Assert
        assert_eq!(mgr.fitted_pipelines().len(), 1);
        assert_eq!(mgr.get_pipeline("clf").unwrap().metrics[0].1, 0.94);
    }
    #[test]
    fn test_evaluate_before_fit_aaa() {
        // Arrange
        let mut p = SklearnPipeline::new("svm", Estimator::SVM, 3).unwrap();
        // Act
        let result = p.evaluate("f1", 0.88);
        // Assert
        assert!(matches!(result, Err(SklearnError::NotFitted(_))));
    }
    #[test]
    fn test_invalid_cv_folds_aaa() {
        // Arrange / Act
        let result = SklearnPipeline::new("bad", Estimator::KNeighbors, 1);
        // Assert
        assert!(matches!(result, Err(SklearnError::InvalidCvFolds(1))));
    }
    #[test]
    fn test_pipeline_not_found_aaa() {
        // Arrange
        let mgr = SklearnManager::new();
        // Act / Assert
        assert!(matches!(
            mgr.get_pipeline("x"),
            Err(SklearnError::PipelineNotFound(_))
        ));
    }

    #[test]
    fn test_pipeline_full_state_transition_aaa() {
        // Arrange
        let mut p = SklearnPipeline::new("pipe", Estimator::LogisticRegression, 3).unwrap();
        // Act & Assert
        assert_eq!(p.state, PipelineState::Unfitted);
        p.fit();
        assert_eq!(p.state, PipelineState::Fitted);
        p.evaluate("f1", 0.8).unwrap();
        assert_eq!(p.state, PipelineState::Evaluated);
    }

    #[test]
    fn test_metrics_accumulate_across_evaluations_aaa() {
        // Arrange
        let mut p = SklearnPipeline::new("m", Estimator::SVM, 5).unwrap();
        p.fit();
        // Act
        p.evaluate("acc", 0.9).unwrap();
        p.evaluate("f1", 0.85).unwrap();
        // Assert
        assert_eq!(p.metrics.len(), 2);
    }

    #[test]
    fn test_estimator_values_aaa() {
        // Arrange / Assert
        assert_eq!(Estimator::RandomForest, Estimator::RandomForest);
        assert_ne!(Estimator::SVM, Estimator::KNeighbors);
    }

    #[test]
    fn test_zero_cv_folds_rejected_aaa() {
        // Arrange / Act / Assert
        assert!(matches!(
            SklearnPipeline::new("x", Estimator::NaiveBayes, 0),
            Err(SklearnError::InvalidCvFolds(0))
        ));
    }
}
