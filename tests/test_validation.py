import logging
import unittest
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

from reporoulette.samplers.bigquery_sampler import BigQuerySampler
from reporoulette.samplers.id_sampler import IDSampler
from reporoulette.samplers.temporal_sampler import TemporalSampler


class ValidationTestSuite(unittest.TestCase):
    """Comprehensive validation test suite for repository sampling methods.

    Tests for correctness, bias detection, and cross-method consistency.
    """

    def setUp(self):
        """Set up test environment with consistent seeds for reproducibility."""
        self.test_seed = 42
        self.id_sampler = IDSampler(seed=self.test_seed, log_level=logging.WARNING)
        self.temporal_sampler = TemporalSampler(
            seed=self.test_seed, log_level=logging.WARNING
        )

    def test_cross_method_consistency_mock(self):
        """Test consistency between different sampling methods using mocked data."""
        # Create consistent mock repository data
        mock_repo_data = {
            "id": 12345,
            "name": "test-repo",
            "full_name": "test-owner/test-repo",
            "owner": {"login": "test-owner"},
            "html_url": "https://github.com/test-owner/test-repo",
            "description": "Test repository",
            "created_at": "2023-01-01T12:00:00Z",
            "updated_at": "2023-01-02T12:00:00Z",
            "pushed_at": "2023-01-03T12:00:00Z",
            "stargazers_count": 10,
            "forks_count": 5,
            "language": "Python",
            "visibility": "public",
        }

        with patch("requests.get") as mock_get:
            # Mock successful response for ID sampler
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = mock_repo_data
            mock_get.return_value = mock_response

            # Mock rate limit checks
            self.id_sampler._check_rate_limit = MagicMock(return_value=1000)

            # Test ID sampler
            id_results = self.id_sampler.sample(n_samples=1, max_attempts=1)

            # Verify basic structure
            self.assertEqual(len(id_results), 1)
            self.assertIn("full_name", id_results[0])
            self.assertIn("language", id_results[0])
            self.assertIn("stargazers_count", id_results[0])

        with patch("requests.get") as mock_get:
            # Mock search API response for temporal sampler
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {
                "total_count": 1,
                "items": [mock_repo_data],
            }
            mock_get.return_value = mock_response

            # Mock rate limit checks
            self.temporal_sampler._check_rate_limit = MagicMock(return_value=1000)

            # Test temporal sampler
            temporal_results = self.temporal_sampler.sample(
                n_samples=1, days_to_sample=1
            )

            # Verify basic structure
            self.assertEqual(len(temporal_results), 1)
            self.assertIn("full_name", temporal_results[0])
            self.assertIn("sampled_from", temporal_results[0])

    def test_repository_data_structure_consistency(self):
        """Test that all samplers return consistent data structures."""
        required_fields = ["full_name", "name", "owner"]
        # Mock data for testing structure
        mock_repo = {
            "updated_at": "2023-01-02T12:00:00Z",
            "private": False,
            "id": 12345,
            "name": "test-repo",
            "full_name": "test-owner/test-repo",
            "owner": {"login": "test-owner"},
            "html_url": "https://github.com/test-owner/test-repo",
            "description": "Test repository",
            "created_at": "2023-01-01T12:00:00Z",
            "language": "Python",
            "stargazers_count": 10,
        }

        with patch("requests.get") as mock_get:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = mock_repo
            mock_get.return_value = mock_response

            self.id_sampler._check_rate_limit = MagicMock(return_value=1000)

            results = self.id_sampler.sample(n_samples=1, max_attempts=1)

            self.assertEqual(len(results), 1)
            repo = results[0]

            # Check required fields
            for field in required_fields:
                self.assertIn(
                    field,
                    repo,
                    f"Required field '{field}' missing from IDSampler result",
                )

            # Validate data types
            self.assertIsInstance(repo["full_name"], str)
            self.assertIsInstance(repo["name"], str)
            self.assertIsInstance(repo["owner"], str)

            # Validate full_name format
            self.assertIn(
                "/", repo["full_name"], "full_name should contain '/' separator"
            )

    def test_sampling_reproducibility(self):
        """Test that sampling is reproducible with same seed.

        Uses a deterministic mock keyed off the probed repository ID, so
        the test exercises the real seeded RNG instead of patching it out.
        """

        def fake_get(url, *args, **kwargs):
            repo_id = int(url.rstrip("/").rsplit("/", 1)[1])
            response = MagicMock()
            if repo_id % 3 == 0:
                response.status_code = 200
                response.json.return_value = {
                    "id": repo_id,
                    "visibility": "public",
                    "name": f"repo{repo_id}",
                    "full_name": f"owner{repo_id}/repo{repo_id}",
                    "owner": {"login": f"owner{repo_id}"},
                    "html_url": f"https://github.com/owner{repo_id}/repo{repo_id}",
                    "created_at": "2023-01-01T12:00:00Z",
                    "updated_at": "2023-01-02T12:00:00Z",
                }
            else:
                response.status_code = 404
                response.text = "Not Found"
            return response

        def run_once():
            # Samplers seed the global random module, so construct each
            # sampler immediately before sampling.
            sampler = IDSampler(seed=42, log_level=logging.WARNING)
            sampler._check_rate_limit = MagicMock(return_value=1000)
            return sampler.sample(n_samples=5, max_attempts=100, min_wait=0)

        with patch("requests.get", side_effect=fake_get), patch("time.sleep"):
            results1 = run_once()
            results2 = run_once()

        self.assertGreater(len(results1), 0)
        self.assertEqual(
            [r["full_name"] for r in results1],
            [r["full_name"] for r in results2],
        )

    def test_success_rate_calculation(self):
        """Test success rate calculation accuracy."""
        # Test with known success/failure pattern
        sampler = IDSampler(seed=42, log_level=logging.WARNING)

        # Simulate attempts and successes
        sampler.attempts = 10
        sampler.success_count = 3

        expected_rate = (3 / 10) * 100  # 30%
        actual_rate = sampler.success_rate

        self.assertEqual(actual_rate, expected_rate)

        # Test zero attempts case
        sampler.attempts = 0
        sampler.success_count = 0
        self.assertEqual(sampler.success_rate, 0.0)

    def test_filter_functionality(self):
        """Test that filtering works correctly across samplers."""
        # Create test repositories with different characteristics
        test_repos = [
            {
                "full_name": "owner1/repo1",
                "name": "repo1",
                "owner": "owner1",
                "language": "Python",
                "stargazers_count": 50,
                "forks_count": 10,
            },
            {
                "full_name": "owner2/repo2",
                "name": "repo2",
                "owner": "owner2",
                "language": "JavaScript",
                "stargazers_count": 5,
                "forks_count": 2,
            },
            {
                "full_name": "owner3/repo3",
                "name": "repo3",
                "owner": "owner3",
                "language": "Python",
                "stargazers_count": 100,
                "forks_count": 25,
            },
        ]

        sampler = IDSampler(log_level=logging.WARNING)

        # Test minimum stars filter
        filtered = sampler._filter_repos(test_repos, min_stars=20)
        self.assertEqual(len(filtered), 2)  # Only repos with >= 20 stars

        # Test language filter
        filtered = sampler._filter_repos(test_repos, languages=["Python"])
        self.assertEqual(len(filtered), 2)  # Only Python repos

        # Test combined filters
        filtered = sampler._filter_repos(test_repos, min_stars=20, languages=["Python"])
        self.assertEqual(len(filtered), 2)  # Python repos with >= 20 stars

    def test_temporal_sampler_date_handling(self):
        """Test temporal sampler's date generation and formatting."""
        # Test date range generation
        start_date = datetime(2023, 1, 1, tzinfo=UTC)
        end_date = datetime(2023, 1, 31, tzinfo=UTC)

        sampler = TemporalSampler(
            start_date=start_date, end_date=end_date, seed=42, log_level=logging.WARNING
        )

        # Test date formatting
        test_date = datetime(2023, 1, 15, 14, 30, 0, tzinfo=UTC)
        start_str, end_str = sampler._format_date_for_query(test_date)

        # Should format to beginning and end of day
        self.assertEqual(start_str, "2023-01-15T00:00:00Z")
        self.assertEqual(end_str, "2023-01-16T00:00:00Z")

        # Test random date generation
        random_date = sampler._random_date()
        self.assertTrue(start_date <= random_date <= end_date)

    def test_bigquery_sampler_query_structure(self):
        """Test BigQuery query generation without credentials.

        RAND(seed) is invalid GoogleSQL; queries must use the seeded
        FARM_FINGERPRINT ordering instead.
        """
        with (
            patch("reporoulette.samplers.bigquery_sampler.BIGQUERY_AVAILABLE", True),
            patch.object(BigQuerySampler, "_init_client"),
        ):
            sampler = BigQuerySampler(seed=self.test_seed, log_level=logging.WARNING)

        self.assertIsNotNone(sampler._seed)

        query = sampler._build_count_query(days_to_sample=1, years_back=1)
        self.assertIn("`githubarchive.day.2*`", query)
        self.assertIn("_TABLE_SUFFIX IN (", query)
        self.assertNotIn("RAND(", query)
