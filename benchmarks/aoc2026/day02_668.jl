function waypoints(input::AbstractString)
    previous = 0
    distance = 0
    length = 0
    last = 6
    for c in strip(input)
        next = if c == 'r'
            0
        elseif c == 'o'
            1
        elseif c == 'y'
            2
        elseif c == 'g'
            3
        elseif c == 'b'
            4
        elseif c == 'v'
            5
        else
            error("Unknown waypoint")
        end
        delta = next - previous
        distance += delta > 0 ? delta : delta + 6
        previous = next
        length += 1
        if next > 0 && next < last
            last = next
        end
    end
    (distance, length * 6 - (6 - last))
end

first, second = waypoints(read(stdin, String))
println(first)
println(second)
