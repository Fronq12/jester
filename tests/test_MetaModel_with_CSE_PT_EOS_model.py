import jax.numpy as jnp
import pytest
from jesterTOV.eos.metamodel.metamodel_CSE_PT import MetaModel_with_CSE_PT_EOS_model
from jesterTOV.tov.gr import GRTOVSolver



class Tes_MM_with_CSE_PT_EOS:
    """Test suite for MyNewEOS model."""

    @pytest.fixture
    def test_initialization(self):
        """Test MetaModel with CSE initialization."""
        # model = MetaModel_with_CSE_PT_EOS_model(
        #     nsat=0.16, nmin_MM_nsat=0.75, nmax_nsat=6.0, ndat_metamodel=50, ndat_CSE=50
        # )
        model = MetaModel_with_CSE_PT_EOS_model()
        
        assert model.nsat == 0.16
        assert model.nmax == 6.0 * 0.16
        assert model.ndat_CSE == 50
        assert model.ndat_metamodel == 50

    def test_construct_eos(self, nep_dict):
        """Test EOS construction with CSE extension."""
        # CSE model requires nb_CSE parameter
        # nb_CSE = 3
        # model = MetaModel_with_CSE_PT_EOS_model(
        #     nsat=0.16, ndat_metamodel=30, ndat_CSE=30, nb_CSE=nb_CSE
        # )
        model = MetaModel_with_CSE_PT_EOS_model()

        # Add break density and CSE grid parameters to NEP dict
        nep_dict_extended = nep_dict.copy()
        nep_dict_extended["nbreak"] = 0.5  # fm^-3

        # Add PT paramters to NEP dict
        nep_dict_extended["n_pt"] = 0.5
        nep_dict_extended["delta_n"] = 0.2

        # Add individual CSE grid point parameters (normalized positions and cs2 values)
        nep_dict_extended["n_CSE_0_u"] = 0.1
        nep_dict_extended["cs2_CSE_0"] = 0.3
        nep_dict_extended["n_CSE_1_u"] = 0.4
        nep_dict_extended["cs2_CSE_1"] = 0.4
        nep_dict_extended["n_CSE_2_u"] = 0.7
        nep_dict_extended["cs2_CSE_2"] = 0.5
        nep_dict_extended["cs2_CSE_3"] = 0.6  # Final cs2 value

        eos_data = model.construct_eos(nep_dict_extended)

        # Check basic properties
        assert len(eos_data.ns) > 0
        assert jnp.all(eos_data.ns > 0)
        assert jnp.all(eos_data.ps > 0)
        assert jnp.all(eos_data.es > 0)
        assert jnp.all(eos_data.cs2 > 0)
        assert jnp.all(eos_data.cs2 <= 1.0)

    def test_construct_eos_shape(self, test_params):
        """Test that construct_eos returns correct array shapes."""
        # nb_CSE = 3
        # model = MetaModel_with_CSE_PT_EOS_model(
        #     nsat=0.16, ndat_metamodel=30, ndat_CSE=30, nb_CSE=nb_CSE
        # )
        model = MetaModel_with_CSE_PT_EOS_model()        
        eos_data = model.construct_eos(test_params)

        # All arrays must have same length
        n = len(eos_data.ns)
        assert len(eos_data.ps) == n
        assert len(eos_data.hs) == n
        assert len(eos_data.es) == n

    def test_causality(self, test_params):
        """Test that sound speed satisfies causality (cs^2 <= 1)."""
        model = MetaModel_with_CSE_PT_EOS_model()
        eos_data = model.construct_eos(test_params)

        assert jnp.all(eos_data.cs2 >= 0.0)
        assert jnp.all(eos_data.cs2 <= 1.0)

    def test_monotonicity(self, test_params):
        """Test that pressure and energy increase with density."""
        model = MetaModel_with_CSE_PT_EOS_model()
        eos_data = model.construct_eos(test_params)

        # Pressure monotonically increasing or platteaueing due to a phase transition
        assert jnp.all(jnp.diff(eos_data.ps) >= 0)

        # Energy monotonically increasing
        assert jnp.all(jnp.diff(eos_data.es) > 0)

    def test_integration_with_tov(self, test_params):
        """Test that EOS works with TOV solver."""
        model = MetaModel_with_CSE_PT_EOS_model()
        eos_data = model.construct_eos(test_params)

        solver = GRTOVSolver()
        family_data = solver.construct_family(
            eos_data,
            ndat=50,
            min_nsat=0.75
        )

        # Should produce physical mass-radius curves
        assert jnp.all(family_data.masses > 0.0)
        assert jnp.all(family_data.radii > 0.0)

    def test_missing_parameter_raises(self):
        """Test that missing parameters cause clear errors."""
        model = MetaModel_with_CSE_PT_EOS_model()

        with pytest.raises(KeyError):
            model.construct_eos({"E_sat": 1,
            "K_sat": 1,
            "Q_sat":1,
            "Z_sat": 1,
            "E_sym":1,
            "L_sym":1,
            "K_sym":1,
            "Q_sym":1,
            "Z_sym":1,
            "nbreak":1
            })  # Missing n_pt, delta_n and all cse points 


