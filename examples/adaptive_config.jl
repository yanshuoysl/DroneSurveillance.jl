using TOML

const DEFAULT_ADAPTIVE_CONFIG = normpath(joinpath(@__DIR__, "..", "config", "bar_pomdp.toml"))
const DEFAULT_ADAPTIVE_OUTPUT = normpath(joinpath(@__DIR__, "..", "test", "output"))

function adaptive_example_model()
    DS = DroneSurveillanceAdaptive
    return DS.DroneSurveillancePOMDP(region_A=DS.DSPos(1,1), obstacles=[DS.DSPos(3,5)])
end

function check_config_keys(table, allowed, section)
    table isa AbstractDict || throw(ArgumentError("$section must be a TOML table"))
    unknown = setdiff(keys(table), allowed)
    isempty(unknown) || throw(ArgumentError("unknown keys in $section: $(join(sort!(collect(unknown)), ", "))"))
    return table
end

function config_value(table, key, type, default)
    haskey(table, key) || return default
    value = table[key]
    value isa type && (type == Bool || !(value isa Bool)) ||
        throw(ArgumentError("$key must be a $type"))
    return value
end

function load_adaptive_config(path)
    config_path = abspath(path)
    document = TOML.parsefile(config_path)
    check_config_keys(document, ("simulation", "planning", "filtering", "faults", "output"), "config")
    section(name, keys) = check_config_keys(get(document, name, Dict()), keys, "[$name]")
    simulation = section("simulation", ("seed", "episode_horizon", "warmup"))
    planning = section("planning", ("lookahead", "uncertainty", "epsilon", "tied_action_rdn", "pdf_samples", "particles"))
    filtering = section("filtering", ("particles",))
    faults = section("faults", ("max_faults", "time_step", "action"))
    output = section("output", ("directory", "generate_gif", "generate_jpgs"))
    directory = config_value(output, "directory", String, DEFAULT_ADAPTIVE_OUTPUT)
    isempty(strip(directory)) && throw(ArgumentError("output directory must be nonempty"))
    return validate_adaptive_settings((;
        config_path, output_root=abspath(dirname(config_path), directory),
        seed=config_value(simulation, "seed", Int, 42),
        H=config_value(simulation, "episode_horizon", Int, 2),
        warmup=config_value(simulation, "warmup", Bool, false),
        lookahead=config_value(planning, "lookahead", Int, 2),
        uncertainty=Symbol(config_value(planning, "uncertainty", String, "cdf")),
        epsilon=Float64(config_value(planning, "epsilon", Real, 0.10)),
        tied_action_rdn=config_value(planning, "tied_action_rdn", Bool, false),
        pdf_samples=config_value(planning, "pdf_samples", Int, 512),
        planning_particles=config_value(planning, "particles", Int, nothing),
        particles=config_value(filtering, "particles", Int, nothing),
        N_f=config_value(faults, "max_faults", Int, 2),
        fault_time_step=config_value(faults, "time_step", Int, nothing),
        fault_type=config_value(faults, "action", Int, nothing),
        generate_gif=config_value(output, "generate_gif", Bool, true),
        generate_jpgs=config_value(output, "generate_jpgs", Bool, nothing)))
end

function validate_adaptive_settings(settings)
    (; seed, H, N_f, lookahead, particles, fault_time_step, fault_type, uncertainty, epsilon, pdf_samples) = settings
    seed >= 0 && H >= 0 && N_f >= 0 || throw(ArgumentError("seed, H and N_f must be nonnegative"))
    lookahead > 0 || throw(ArgumentError("planning lookahead L must be positive"))
    particles === nothing || particles > 0 || throw(ArgumentError("particle count must be positive"))
    settings.planning_particles === nothing || settings.planning_particles > 0 ||
        throw(ArgumentError("planning particle count must be positive"))
    DroneSurveillanceAdaptive.check_uncertainty_method(uncertainty)
    0 < epsilon < 1 || throw(ArgumentError("epsilon must be strictly between 0 and 1"))
    uncertainty == :pdf && pdf_samples <= 0 && throw(ArgumentError("pdf_samples must be positive"))
    if fault_time_step !== nothing
        1 <= fault_time_step <= H || throw(ArgumentError("fault time step must be inside 1:H"))
        N_f >= 1 || throw(ArgumentError("a scheduled fault requires at least one fault"))
    end
    if fault_type !== nothing
        fault_type in 1:6 || throw(ArgumentError("fault action must be an action ID from 1 to 6"))
        fault_time_step === nothing && throw(ArgumentError("a fault action requires a scheduled time step"))
    end
    return settings
end
