using Pkg
Pkg.activate(".")
include(joinpath(@__DIR__, "..", "src", "SNN.jl"))

using .SNN
using .SNN.Network: SORN, create_sorn
using .SNN.Simulation: simulate!
using .SNN.Encoding: generate_input

function bench_neuron_update()
    net = create_sorn(n_exc=80, n_inh=20, n_input=100, seed=1)
    inp = generate_input(100, 10; base_rate=0.1, seed=1)
    @time simulate!(net, inp; verbose=false)
end

function bench_full_sim()
    net = create_sorn(n_exc=80, n_inh=20, n_input=100, seed=1)
    inp = generate_input(100, 1000; base_rate=0.1, seed=1)
    @time simulate!(net, inp; verbose=false)
end

function bench_large_sim()
    net = create_sorn(n_exc=500, n_inh=125, n_input=500, seed=1)
    inp = generate_input(500, 2000; base_rate=0.1, seed=1)
    @time simulate!(net, inp; verbose=false)
end

function main()
    let net = create_sorn(n_exc=10, n_inh=2, n_input=5, seed=1)
        inp = generate_input(5, 10; base_rate=0.1)
        simulate!(net, inp; verbose=false)
    end

    println("=" ^ 50)
    println("SORN Benchmark Suite")
    println("=" ^ 50)

    println("\n1. Short simulation (100 neurons, 10ms):")
    bench_neuron_update()

    println("\n2. Full simulation (100 neurons, 1000ms):")
    bench_full_sim()

    println("\n3. Large simulation (625 neurons, 2000ms):")
    bench_large_sim()

    println("\nBenchmark complete.")
end

main()
