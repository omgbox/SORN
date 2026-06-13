using Pkg
Pkg.activate(".")
include(joinpath(@__DIR__, "..", "src", "SNN.jl"))

using .SNN
using .SNN.Network: SORN, create_sorn
using .SNN.Simulation: simulate!, SimResult
using .SNN.Encoding: poisson_encode, temporal_encode, generate_input

function main()
    # Warmup: pre-compile all function signatures
    let net = create_sorn(n_exc=10, n_inh=2, n_input=5, seed=1)
        inp = generate_input(5, 10; base_rate=0.1)
        simulate!(net, inp; verbose=false)
    end

    println("=" ^ 60)
    println("SORN - Self-Organizing Recurrent Neural Network")
    println("=" ^ 60)

    # --- Demo 1: Network Creation ---
    println("\n--- Demo 1: Network Creation ---")
    net = create_sorn(n_exc=80, n_inh=20, n_input=100, connectivity=0.15, seed=42)
    n_exc = net.exc.n
    n_inh = net.inh.n
    n_total = n_exc + n_inh
    println("Network: $n_exc E + $n_inh I = $n_total neurons")
    println("E->E connections: $(count(>(0.0), net.W_EE))")
    println("I->E connections: $(count(>(0.0), net.W_IE))")

    # --- Demo 2: Input Encoding ---
    println("\n--- Demo 2: Poisson Input Encoding ---")
    n_timesteps = 1000
    input_spikes = poisson_encode(100, n_timesteps; rate=0.1, seed=42)
    println("Input matrix: $(size(input_spikes))")
    println("Input spike count: $(sum(input_spikes))")
    println("Input rate: $(round(sum(input_spikes) / length(input_spikes) * 100, digits=2))%")

    # --- Demo 3: Simulation ---
    println("\n--- Demo 3: Network Simulation ---")
    println("Running $(n_timesteps)ms simulation...")
    result = simulate!(net, input_spikes; verbose=true, dt=net.dt)

    # --- Demo 4: Self-Organization ---
    println("\n--- Demo 4: Self-Organization ---")
    if length(result.weights) >= 2
        w0 = result.weights[1]
        w1 = result.weights[end]
        println("Mean |W|: $(round(w0, digits=4)) -> $(round(w1, digits=4))")
        println("Change: $(round((w1 - w0) / max(w0, 1e-10) * 100, digits=1))%")
    end

    # E/I balance
    exc_spikes = sum(result.spikes[1:n_exc, :])
    inh_spikes = sum(result.spikes[(n_exc+1):end, :])
    exc_rate = exc_spikes / (n_exc * n_timesteps)
    inh_rate = inh_spikes / (n_inh * n_timesteps)
    println("\nE/I balance:")
    println("  E rate: $(round(exc_rate * 100, digits=2))%")
    println("  I rate: $(round(inh_rate * 100, digits=2))%")
    println("  E/I ratio: $(round(exc_rate / max(inh_rate, 1e-10), digits=2))")

    # --- Demo 5: Temporal Encoding ---
    println("\n--- Demo 5: Temporal Encoding ---")
    intensities = [0.9, 0.7, 0.5, 0.3, 0.1, 0.0, 0.2, 0.4, 0.6, 0.8]
    temp_spikes = temporal_encode(intensities, 100)
    for i in 1:10
        t_spike = findfirst(temp_spikes[i, :])
        status = t_spike !== nothing ? "spike at t=$t_spike" : "no spike"
        println("  Neuron $i (I=$(intensities[i])) -> $status")
    end

    # --- Demo 6: Robustness ---
    println("\n--- Demo 6: Network Robustness ---")
    for rf in [0.5, 1.0, 2.0]
        inp = generate_input(100, 500; base_rate=0.1 * rf, seed=123)
        net_t = create_sorn(n_exc=40, n_inh=10, n_input=100, seed=123)
        res = simulate!(net_t, inp; verbose=false, dt=net_t.dt)
        avg = sum(res.spikes) / (50 * 500)
        println("  Rate $(rf)x -> $(round(avg * 100, digits=2))%")
    end

    println("\n" * "=" ^ 60)
    println("All demos completed successfully!")
    println("=" ^ 60)
end

main()
